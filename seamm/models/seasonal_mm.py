"""SeasonalMM: seasons (and optionally sensors) as modalities of a masked fusion transformer.

Token grids are kept per *unit*: one per slot (`sensor_fusion` sum/concat) or per slot x sensor
(`tokens`), unit `u = slot * S_u + sensor_index`. Groups (what masks act on) are sets of units.
Stems run once per call over every valid frame of a sensor; the frames of each (sample, season) are
then pooled into one unit: a mean of their tokens, an attention pool, or (`slot_pool="ltae"`) an L-TAE
per stem over the time series of the season. Each mask gathers its units' tokens, and masks that keep
the same number of units share one batched transformer call.
"""

import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.utils.checkpoint import checkpoint

from seamm.constants import N_SLOTS, SEASON_ABBR, SENSORS
from seamm.models.embeddings import DOYEncoding, GeoEncoding, LearnedEmbedding, SinCosPosition2D
from seamm.models.fusion import AttentionSlotPool, Block, FusionTransformer, init_vit_
from seamm.models.heads import Projector
from seamm.models.ltae import LTAE2d
from seamm.models.stems import MISSING_BANDS, build_stem
from seamm.utils.misc import recompute

SENSOR_FUSIONS = ("sum", "block", "tokens", "concat")
GROUP_AXES = ("season", "sensor", "season_sensor")
POOLS = ("cls", "mean")
SLOT_POOLS = ("mean", "attn", "ltae")
STEM_SHARINGS = ("shared", "per_season")
OUT_MODES = ("pooled", "pooled+valid", "features", "tokens", "pooled+tokens")
PYRAMID_SOURCES = ("fusion", "hybrid")
GROUP_AGGS = ("concat", "mean")
CONCAT_STREAM = "concat"
NECK_SCALES = (4.0, 2.0, 1.0, 0.5)

log = logging.getLogger(__name__)


def _plain(v):
    if isinstance(v, (DictConfig, ListConfig)):
        return OmegaConf.to_container(v, resolve=True)
    return v


def _mean_by_index(values: torch.Tensor, index: torch.Tensor, n: int):
    """Average the rows of `values` [N, ...] into `n` buckets `index` [N] -> (means [n, ...], counts [n])."""
    counts = torch.bincount(index, minlength=n)
    sums = values.new_zeros((n,) + tuple(values.shape[1:])).index_add(0, index, values)
    denom = counts.clamp(min=1).to(values.dtype).view(-1, *([1] * (values.dim() - 1)))
    return sums / denom, counts


class SeasonalMM(nn.Module):
    DOWNSTREAM_ONLY = ("slot_pool.",)

    def __init__(self, input_bands: dict, stem: dict, sensor_fusion: str = "sum",
                 group_axis: str = "season", fusion: dict | None = None, pool: str = "cls",
                 slot_pool: str = "mean", doy_encoding: dict | None = None,
                 geo_encoding: bool | dict = False, projector: dict | None = None,
                 pyramid: dict | None = None, input_size: int = 224,
                 missing_bands: str = "zero", stem_sharing: str = "shared", sensor_block: dict | None = None,
                 ltae: dict | None = None, stem_checkpoint: int = 0):
        super().__init__()
        input_bands, stem, fusion = _plain(input_bands), dict(_plain(stem)), dict(_plain(fusion) or {})
        doy_encoding, geo_encoding = _plain(doy_encoding), _plain(geo_encoding)
        projector, pyramid = _plain(projector), dict(_plain(pyramid) or {})
        for name, value, allowed in (("sensor_fusion", sensor_fusion, SENSOR_FUSIONS),
                                     ("group_axis", group_axis, GROUP_AXES), ("pool", pool, POOLS),
                                     ("slot_pool", slot_pool, SLOT_POOLS),
                                     ("stem_sharing", stem_sharing, STEM_SHARINGS)):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
        if missing_bands not in MISSING_BANDS:
            raise ValueError(f"missing_bands must be one of {MISSING_BANDS}, got {missing_bands!r}")
        if not input_bands:
            raise ValueError("input_bands is empty")
        self.sensors = [s for s in SENSORS if s in input_bands] + [s for s in input_bands if s not in SENSORS]
        self.input_bands = {s: list(input_bands[s]) for s in self.sensors}
        self.sensor_fusion, self.group_axis, self.pool = sensor_fusion, group_axis, pool
        self.input_size = int(input_size)
        self.missing_bands = missing_bands
        self._frozen = False

        # Streams: one stem per sensor, or one stem over the concatenated channels.
        if sensor_fusion == "concat":
            self.streams = [CONCAT_STREAM]
            stream_bands = {CONCAT_STREAM: [b for s in self.sensors for b in self.input_bands[s]]}
        else:
            self.streams = list(self.sensors)
            stream_bands = dict(self.input_bands)
        stem_cfg = dict(stem)
        stem_name = stem_cfg.pop("name", "alexnet")
        stem_cfg["missing_bands"] = missing_bands
        # per_season: one stem and converter per stream and season; frames go to their season's.
        self.stem_sharing = stem_sharing
        n_copies = N_SLOTS if stem_sharing == "per_season" else 1

        def replicate(make):
            return make() if n_copies == 1 else nn.ModuleList([make() for _ in range(n_copies)])

        self.stems = nn.ModuleDict({st: replicate(lambda st=st: build_stem(
            stem_name, stream_bands[st], input_size=self.input_size, **stem_cfg)) for st in self.streams})
        first = self._stem_module(self.streams[0])
        self.stem_channels = list(first.out_channels)
        # Hybrid pyramid: the stem levels it uses (default all) and, for single-resolution stems, their neck scales
        # followed by the fusion output's (default None: the levels already form a pyramid).
        self.stem_pyramid = list(getattr(first, "pyramid_levels", None) or range(len(self.stem_channels)))
        self.stem_neck = getattr(first, "neck_scales", None)
        self.stem_frozen = bool(getattr(first, "frozen_backbone", False))

        self.fusion = FusionTransformer(**fusion)
        self.width = D = self.fusion.width
        self.converters = nn.ModuleDict({st: replicate(lambda: nn.Conv2d(self.stem_channels[-1], D, 1))
                                         for st in self.streams})
        self.grid_size = tuple(first.grid_sizes(self.input_size, self.input_size)[-1])
        self.pos = SinCosPosition2D(D, self.grid_size)
        self.sensor_embed = LearnedEmbedding(len(self.streams), D)
        self.season_embed = LearnedEmbedding(N_SLOTS, D)
        doy_cfg = dict(doy_encoding or {})
        self.doy_encoding = DOYEncoding(D, **{k: v for k, v in doy_cfg.items() if k != "enabled"}) \
            if doy_cfg.get("enabled", False) else None
        geo_cfg = dict(geo_encoding) if isinstance(geo_encoding, dict) else {"enabled": bool(geo_encoding)}
        self.geo_encoding = GeoEncoding(D, **{k: v for k, v in geo_cfg.items() if k != "enabled"}) \
            if geo_cfg.get("enabled", False) else None
        self.slot_pool = AttentionSlotPool(D) if slot_pool == "attn" else None
        # slot_pool="ltae": one LTAE2d per stem maps the frames of each (sample, season) to one map of the
        # stem's last level; the other levels are pooled with its attention (U-TAE). Positions: days since
        # `reference_date` (0 without one).
        self.season_ltae, self.ltae_reference = None, None
        if slot_pool == "ltae":
            if sensor_fusion == "concat" or self.doy_encoding is not None:
                raise ValueError("slot_pool='ltae' needs one stem per sensor and no doy_encoding")
            lt = dict(_plain(ltae) or {})
            C, heads = self.stem_channels[-1], int(lt.get("n_head", 16))
            if any(c % heads for c in self.stem_channels):
                raise ValueError(f"stem channels {self.stem_channels} must be divisible by ltae.n_head={heads}")
            self.season_ltae = nn.ModuleDict({st: LTAE2d(
                in_channels=C, n_head=heads, d_k=int(lt.get("d_k", 4)), mlp=[C, C],
                dropout=float(lt.get("dropout", 0.2)), d_model=C, T=int(lt.get("T", 1000)), return_att=True,
                positional_encoding="normal") for st in self.streams})
            ref = lt.get("reference_date")
            if ref:
                self.ltae_reference = int((np.datetime64(str(ref), "D") - np.datetime64("1970-01-01", "D")).astype(int))
        self.stem_checkpoint = int(stem_checkpoint or 0)
        # sensor_fusion="block": a shallow transformer over the S x L tokens of each season (absent
        # sensors masked), then per-position attention pooling over sensors (zero-init query = mean).
        self.sensor_blocks = self.sensor_pool = None
        if sensor_fusion == "block":
            if len(self.streams) < 2:
                raise ValueError("sensor_fusion='block' needs at least two sensors")
            sb = dict(_plain(sensor_block) or {})
            heads = int(sb.get("heads") or self.fusion.heads)
            self.sensor_blocks = nn.ModuleList([
                Block(D, heads, float(sb.get("mlp_ratio", 4.0)), 0.0, sb.get("act", "quick_gelu"))
                for _ in range(int(sb.get("depth", 1)))])
            init_vit_(self.sensor_blocks)
            self.sensor_pool = AttentionSlotPool(D)
        self.projector = Projector(D, **projector) if projector is not None else None

        self.units_per_slot = len(self.streams) if sensor_fusion == "tokens" else 1
        self.n_units = N_SLOTS * self.units_per_slot
        unit = torch.arange(self.n_units)
        unit_slot = unit // self.units_per_slot
        self.register_buffer("unit_slot", unit_slot, persistent=False)
        if group_axis == "season":
            unit_group = unit_slot
            self.group_names = list(SEASON_ABBR)
        else:
            if self.units_per_slot != len(self.sensors):
                raise ValueError(f"group_axis={group_axis!r} needs sensor_fusion='tokens' "
                                 f"(sensors must stay separate tokens)")
            if group_axis == "sensor":
                unit_group = unit % self.units_per_slot
                self.group_names = list(self.sensors)
            else:
                unit_group = unit
                self.group_names = [f"{SEASON_ABBR[t]}_{s}" for t in range(N_SLOTS) for s in self.sensors]
        self.n_groups = len(self.group_names)
        self.prune_absent_units = True  # leave units without data in the whole batch out of the sequences
        self.reports_validity = True  # forward(out='pooled+valid') gives the per-mask data validity
        self._unit_group = unit_group  # stays on CPU: masks are indexed on the host
        self.register_buffer("group_units", torch.stack(
            [(unit_group == g).nonzero().squeeze(1) for g in range(self.n_groups)]), persistent=False)

        self.pyramid_source = pyramid.get("source", "fusion")
        self.group_agg = pyramid.get("group_agg", "concat")
        if self.pyramid_source not in PYRAMID_SOURCES:
            raise ValueError(f"pyramid.source must be one of {PYRAMID_SOURCES}, got {self.pyramid_source!r}")
        if self.group_agg not in GROUP_AGGS:
            raise ValueError(f"pyramid.group_agg must be one of {GROUP_AGGS}, got {self.group_agg!r}")
        layers = pyramid.get("layers") or self.fusion.default_layers(4)
        self.pyramid_layers = [int(i) for i in layers]
        if any(not 0 <= i < self.fusion.depth for i in self.pyramid_layers):
            raise ValueError(f"pyramid.layers {self.pyramid_layers} out of range for depth {self.fusion.depth}")

    @property
    def output_dims(self) -> list[int]:
        k = self.n_units if self.group_agg == "concat" else 1
        if self.pyramid_source == "fusion":
            return [k * self.width] * len(self.pyramid_layers)
        S = len(self.streams)
        k_stem = N_SLOTS * S if self.group_agg == "concat" else S
        return [k_stem * self.stem_channels[i] for i in self.stem_pyramid] + [k * self.width]

    @property
    def neck_scales(self) -> list[float] | None:
        if self.pyramid_source == "hybrid":
            return list(self.stem_neck) if self.stem_neck else None
        n = len(self.pyramid_layers)
        return [NECK_SCALES[int(4 * i / n)] for i in range(n)]

    @property
    def tokens_per_group(self) -> int:
        return self.group_units.shape[1] * self.grid_size[0] * self.grid_size[1]

    def full_mask(self) -> torch.Tensor:
        return torch.ones(1, self.n_groups, dtype=torch.bool)

    def mask(self, groups) -> torch.Tensor:
        """BoolTensor[1, G] keeping the given group names or indices."""
        m = torch.zeros(1, self.n_groups, dtype=torch.bool)
        for g in groups:
            m[0, self.group_names.index(g) if isinstance(g, str) else int(g)] = True
        return m

    def mask_name(self, mask) -> str:
        return "+".join(n for n, keep in zip(self.group_names, torch.as_tensor(mask).flatten().tolist()) if keep)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        if self.projector is None:
            raise RuntimeError("This model was built without a projector")
        return self.projector(z)

    def freeze(self, frozen: bool = True) -> None:
        """Freeze every parameter except the downstream-only ones (`slot_pool="attn"`); the stems
        then run under no_grad. Keep grad enabled if `downstream_parameters()` is not empty."""
        self._frozen = frozen
        for name, p in self.named_parameters():
            p.requires_grad_(not frozen or name.startswith(self.DOWNSTREAM_ONLY))

    def downstream_parameters(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if n.startswith(self.DOWNSTREAM_ONLY)]

    def _as_masks(self, masks) -> torch.Tensor:
        if masks is None:
            return self.full_mask()
        m = torch.as_tensor(masks).detach().to("cpu", torch.bool)
        if m.dim() == 1:
            m = m[None]
        if m.dim() != 2 or m.shape[1] != self.n_groups:
            raise ValueError(f"masks must be [K, {self.n_groups}], got {tuple(m.shape)}")
        if not m.any(1).all():
            raise ValueError("every mask must keep at least one group")
        return m

    def _stream_inputs(self, x: dict) -> dict:
        """Per stream: (frames [B, C, T, H, W], slot [B, T], doy [B, T] | None, band_mask | None).

        band_mask is BoolTensor [B, C] (per sample) or [B, T, C] (per frame), True = band present,
        None = all present. With `sensor_fusion="concat"` the sensors are paired frame by frame:
        a frame missing in one sensor (slot -1) has its channels zeroed and marked absent, and the
        pair takes the slot (and date) of the sensor that has it.
        """
        frames = {s: (f.unsqueeze(2) if f.dim() == 4 else f) for s, f in x["frames"].items()}
        slots, doys, bmasks = x["slot"], x.get("doy") or {}, x.get("band_mask") or {}
        for s in self.sensors:
            if s in frames and frames[s].shape[1] != len(self.input_bands[s]):
                raise ValueError(f"{s}: {frames[s].shape[1]} channels, expected {len(self.input_bands[s])}")
        if self.sensor_fusion != "concat":
            return {s: (frames[s], slots[s], doys.get(s), bmasks.get(s)) if s in frames else None
                    for s in self.sensors}
        missing = [s for s in self.sensors if s not in frames]
        if missing:
            raise ValueError(f"sensor_fusion='concat' needs every sensor; missing {missing}")
        ref = self.sensors[0]
        for s in self.sensors[1:]:
            if frames[s].shape[2:] != frames[ref].shape[2:] or slots[s].shape != slots[ref].shape:
                raise ValueError(f"sensor_fusion='concat' needs frame-aligned sensors (same T and size); "
                                 f"{s} and {ref} differ")
        B, T = slots[ref].shape
        sl = torch.stack([slots[s] for s in self.sensors])  # [S, B, T]
        valid = sl >= 0
        lo = sl.masked_fill(~valid, N_SLOTS).amin(0)
        slot = sl.amax(0)
        if bool(((lo != slot) & (lo < N_SLOTS)).any()):
            raise ValueError("sensor_fusion='concat' needs frame-aligned sensors: a frame has different "
                             "slots in different sensors (a slot of -1 is allowed and counts as missing)")
        dev = sl.device
        masks = [(bmasks[s].to(dev).bool() if s in bmasks else torch.ones(B, len(self.input_bands[s]),
                                                                           dtype=torch.bool, device=dev))
                 for s in self.sensors]
        masks = [m[:, None].expand(B, T, -1) if m.dim() == 2 else m for m in masks]
        band_mask = torch.cat([m & valid[i][:, :, None] for i, m in enumerate(masks)], dim=-1)
        any_dropped = bool((~valid).any())
        cat_frames = [f * valid[i][:, None, :, None, None].to(f.dtype) if any_dropped else f
                      for i, f in enumerate(frames[s] for s in self.sensors)]
        doy = None
        if any(s in doys for s in self.sensors):
            doy = torch.zeros(B, T, device=dev)
            for i in reversed(range(len(self.sensors))):  # the first valid sensor wins
                s = self.sensors[i]
                if s in doys:
                    doy = torch.where(valid[i], doys[s].to(dev).float(), doy)
        return {CONCAT_STREAM: (torch.cat(cat_frames, dim=1), slot, doy, band_mask)}

    def _attn_pool(self, tok: torch.Tensor, j: torch.Tensor, n: int):
        counts = torch.bincount(j, minlength=n)
        order = torch.argsort(j, stable=True)
        starts = torch.cumsum(counts, 0) - counts
        rank = torch.empty_like(j)
        rank[order] = torch.arange(j.numel(), device=j.device) - starts[j[order]]
        occupied = (counts > 0).nonzero().squeeze(1)
        row = torch.cumsum(counts > 0, 0) - 1
        M, Fr = occupied.numel(), int(counts.max())
        padded = tok.new_zeros(M, Fr, *tok.shape[1:]).index_put((row[j], rank), tok)
        valid = torch.zeros(M, Fr, dtype=torch.bool, device=tok.device).index_put(
            (row[j], rank), torch.ones_like(j, dtype=torch.bool))
        pooled = self.slot_pool(padded, valid)
        return tok.new_zeros(n, *tok.shape[1:]).index_copy(0, occupied, pooled), counts

    def _stem_levels(self, st: str, f, b_idx, t_idx, s_idx, bm, keep_levels: bool) -> list:
        """Stem levels of the frames (b_idx, t_idx) of stream `st` (only the last one unless keep_levels).
        With stem_checkpoint > 0 and grad on, chunks of that many frames are recomputed in backward."""
        def run(ib, it, ss, bmk):
            levels = self._by_season(self.stems[st], ss, f[ib, :, it], band_mask=bmk, is_stem=True)
            return tuple(levels) if keep_levels else (levels[-1],)

        if self._frozen:
            with torch.no_grad():
                return list(run(b_idx, t_idx, s_idx, bm))
        if not (self.stem_checkpoint and torch.is_grad_enabled()) or self.stem_frozen:
            return list(run(b_idx, t_idx, s_idx, bm))
        k, parts = self.stem_checkpoint, []
        for a in range(0, b_idx.numel(), k):
            sl = slice(a, a + k)
            parts.append(checkpoint(run, b_idx[sl], t_idx[sl], s_idx[sl], None if bm is None else bm[sl],
                                    use_reentrant=False))
        return [torch.cat([p[i] for p in parts]) for i in range(len(parts[0]))]

    def _ltae_units(self, si: int, st: str, levels: list, j, n: int, days, b_idx, t_idx, geo, grid,
                    keep_levels: bool):
        """slot_pool="ltae": the frames of each (sample, season) row j -> tokens [n, L, D], frame counts
        [n] and, with keep_levels, the stem levels pooled with the L-TAE attention ([n, C_l, h_l, w_l])."""
        counts = torch.bincount(j, minlength=n)
        occupied = (counts > 0).nonzero().squeeze(1)
        order = torch.argsort(j, stable=True)
        starts = torch.cumsum(counts, 0) - counts
        rank = torch.empty_like(j)
        rank[order] = torch.arange(j.numel(), device=j.device) - starts[j[order]]
        row = (torch.cumsum(counts > 0, 0) - 1)[j]
        M, Fr = occupied.numel(), int(counts.max())
        valid = torch.zeros(M, Fr, dtype=torch.bool, device=j.device).index_put(
            (row, rank), torch.ones_like(j, dtype=torch.bool))
        pos = torch.zeros(M, Fr, device=j.device)
        if days is not None and self.ltae_reference is not None:
            pos = pos.index_put((row, rank), days.to(j.device).float()[b_idx, t_idx] - self.ltae_reference)
        last = levels[-1]
        seq = last.new_zeros(M, Fr, *last.shape[1:]).index_put((row, rank), last).transpose(1, 2)
        ltae, bp = self.season_ltae[st], {"time_linear": pos}
        if self.stem_checkpoint and torch.is_grad_enabled() and not self._frozen:
            out, att = recompute(ltae, seq, bp, ~valid, modules=(ltae,))
        else:
            out, att = ltae(seq, batch_positions=bp, pad_mask=~valid)
        tok = self._by_season(self.converters[st], occupied % N_SLOTS, out).flatten(2).transpose(1, 2)
        tok = tok + (self.pos(*grid) + self.sensor_embed.weight[si]).to(tok.dtype)
        if geo is not None:
            tok = tok + geo[occupied // N_SLOTS].to(tok.dtype)[:, None]
        tokens = tok.new_zeros(n, *tok.shape[1:]).index_copy(0, occupied, tok)
        lv = None
        if keep_levels:
            lv = [self._attention_pool_level(lvl, att, row, rank, valid) for lvl in levels[:-1]] + [out]
            lv = [o.new_zeros(n, *o.shape[1:]).index_copy(0, occupied, o).to(tok.dtype) for o in lv]
        return tokens, counts, lv

    @staticmethod
    def _attention_pool_level(level, att, row, rank, valid):
        """U-TAE's group-wise temporal pooling: the L-TAE attention [heads, M, F, h, w], resized to the
        level, weights the frames of each head's channel group. level [N, C, h_l, w_l] -> [M, C, h_l, w_l]."""
        heads, M, Fr = att.shape[:3]
        hl, wl = level.shape[-2:]
        a = att.reshape(heads * M, Fr, *att.shape[-2:]).float()
        if hl > a.shape[-2]:
            a = F.interpolate(a, size=(hl, wl), mode="bilinear", align_corners=False)
        else:
            a = F.adaptive_avg_pool2d(a, (hl, wl))
        a = a.view(heads, M, Fr, hl, wl) * valid[None, :, :, None, None]
        seq = level.new_zeros(M, Fr, *level.shape[1:]).index_put((row, rank), level)
        groups = seq.view(M, Fr, heads, -1, hl, wl).float()
        return torch.einsum("hmfxy,mfhcxy->mhcxy", a, groups).reshape(M, -1, hl, wl)

    def encode(self, x: dict, keep_levels: bool = False) -> dict:
        """Stems, converters, frame codes, slot pooling, sensor fusion and season embedding.

        Returns tokens [B, U, L, D], present [B, U], grid (h, w) and, with `keep_levels`, the
        slot-pooled stem levels as a list of [B, U, C_l, h_l, w_l].
        """
        inputs = self._stream_inputs(x)
        given = [v for v in inputs.values() if v is not None]
        if not given:
            raise ValueError(f"the input has none of the sensors {self.sensors}")
        B, _, _, H, W = given[0][0].shape
        device = given[0][0].device
        lat = x.get("lat")
        lat = torch.zeros(B, device=device) if lat is None else lat.to(device).float()
        lon = x.get("lon")
        lon = torch.zeros(B, device=device) if lon is None else lon.to(device).float()
        geo = self.geo_encoding(lat, lon) if self.geo_encoding is not None else None
        level_sizes = self._stem_module(self.streams[0]).grid_sizes(H, W)
        h, w = level_sizes[-1]
        L, D, n = h * w, self.width, B * N_SLOTS

        toks, pres, lvls = [], [], []
        for si, st in enumerate(self.streams):
            inp = inputs[st]
            slot = inp[1].to(device) if inp is not None else None
            if inp is not None and inp[0].shape[-2:] != (H, W):
                raise ValueError("every sensor must have the same spatial size")
            if slot is not None and bool((slot >= N_SLOTS).any()):
                raise ValueError(f"slot values must be in [-1, {N_SLOTS - 1}]")
            b_idx, t_idx = (slot >= 0).nonzero(as_tuple=True) if slot is not None else (None, None)
            if inp is None or b_idx.numel() == 0:
                dtype = toks[0].dtype if toks else torch.get_autocast_dtype(device.type) \
                    if torch.is_autocast_enabled(device.type) else torch.float32
                toks.append(torch.zeros(n, L, D, device=device, dtype=dtype))
                pres.append(torch.zeros(n, dtype=torch.bool, device=device))
                if keep_levels:
                    lvls.append([torch.zeros(n, c, *hw, device=device, dtype=dtype)
                                 for c, hw in zip(self.stem_channels, level_sizes)])
                continue
            f, doy, bm = inp[0], inp[2], inp[3]
            j = b_idx * N_SLOTS + slot[b_idx, t_idx]
            if bm is not None:
                bm = bm.to(device)
                bm = bm[b_idx] if bm.dim() == 2 else bm[b_idx, t_idx]
            s_idx = slot[b_idx, t_idx]
            levels = self._stem_levels(st, f, b_idx, t_idx, s_idx, bm, keep_levels)
            if self.season_ltae is not None:
                days = (x.get("days") or {}).get(st)
                tok, counts, lv = self._ltae_units(si, st, levels, j, n, days, b_idx, t_idx, geo, (h, w), keep_levels)
                toks.append(tok)
                pres.append(counts > 0)
                if keep_levels:
                    lvls.append(lv)
                continue
            tok = self._by_season(self.converters[st], s_idx, levels[-1]).flatten(2).transpose(1, 2)
            tok = tok + (self.pos(h, w) + self.sensor_embed.weight[si]).to(tok.dtype)
            if self.doy_encoding is not None:
                d = doy.to(device)[b_idx, t_idx] if doy is not None else torch.zeros_like(lat[b_idx])
                tok = tok + self.doy_encoding(d, lat[b_idx]).to(tok.dtype)[:, None]
            if geo is not None:
                tok = tok + geo[b_idx].to(tok.dtype)[:, None]
            pooled, counts = (_mean_by_index(tok, j, n) if self.slot_pool is None
                              else self._attn_pool(tok, j, n))
            toks.append(pooled)
            pres.append(counts > 0)
            if keep_levels:
                lvls.append([_mean_by_index(lv, j, n)[0] for lv in levels])

        if self.sensor_fusion == "block":
            tokens, present = self._fuse_sensors(toks, pres)
            per_stream = 1
        elif self.sensor_fusion == "sum" and len(self.streams) > 1:
            wts = torch.stack(pres).to(toks[0].dtype)  # [S, n]
            cnt = wts.sum(0).clamp(min=1)

            def fuse(xs):
                shape = (-1,) + (1,) * (xs[0].dim() - 1)
                return sum(t * wt.view(shape) for t, wt in zip(xs, wts)) / cnt.view(shape)
            tokens, present = fuse(toks), torch.stack(pres).any(0)
            per_stream = 1
        else:
            per_stream = len(self.streams)
            tokens, present = torch.stack(toks, 1), torch.stack(pres, 1)  # [n, S, ...]
        U = N_SLOTS * per_stream
        tokens = tokens.reshape(B, U, L, D)
        tokens = tokens + self.season_embed.weight[self.unit_slot].to(tokens.dtype)[None, :, None]
        out = {"tokens": tokens, "present": present.reshape(B, U), "grid": (h, w), "levels": None}
        if keep_levels:
            # Stem maps stay separate per sensor stream even when tokens are summed (channel i of two
            # stems has no shared meaning). Unit = slot * S + stream.
            S = len(self.streams)
            out["levels"] = [torch.stack([lv[i] for lv in lvls], 1).reshape(B, N_SLOTS * S, *lvls[0][i].shape[-3:])
                             for i in range(len(self.stem_channels))]
            out["level_present"] = torch.stack(pres, 1).reshape(B, N_SLOTS * S)
        return out

    def _fuse_sensors(self, toks: list, pres: list):
        """sensor_fusion="block": per (sample, season) [S, L, D] tokens -> [L, D]."""
        X, P = torch.stack(toks, 1), torch.stack(pres, 1)  # [n, S, L, D], [n, S]
        n, S, L, D = X.shape
        present = P.any(1)
        out = X.new_zeros(n, L, D)
        rows = present.nonzero().squeeze(1)
        if rows.numel() == 0:
            return out, present
        x, p = X[rows].reshape(-1, S * L, D), P[rows]
        keep = p[:, :, None].expand(-1, S, L).reshape(-1, S * L)
        mask = None if bool(keep.all()) else keep[:, None, None, :]
        for blk in self.sensor_blocks:
            x = blk(x, mask)
        pooled = self.sensor_pool(x.reshape(-1, S, L, D), p)
        return out.index_copy(0, rows, pooled.to(out.dtype)), present

    def _fuse(self, enc: dict, masks: torch.Tensor, capture: int | None = None, return_layers=None):
        """Run the fusion transformer for every mask; masks keeping the same number of units share
        one call. Units without data anywhere in the batch are left out of the sequences (they would
        only be padding; the result is the same), and a mask without data in the batch is skipped.
        Returns pooled [K, B, D], the mask validity [K, B] (the sample has data in at least one of the
        mask's units; pooled rows of invalid samples are placeholders) and, for mask index `capture`,
        its full output."""
        tokens, present = enc["tokens"], enc["present"]
        B, U, L, D = tokens.shape
        device = tokens.device
        flat = tokens.reshape(B, U * L, D)
        keep = masks[:, self._unit_group]  # [K, U]
        if self.prune_absent_units:
            keep = keep & present.any(0).cpu()[None]
        K = masks.shape[0]
        units_k = [keep[k].nonzero().squeeze(1) for k in range(K)]
        by_size = {}
        for k, u in enumerate(units_k):
            if u.numel():
                by_size.setdefault(u.numel(), []).append(k)
        pooled, captured = [None] * K, None
        valid = torch.zeros(K, B, dtype=torch.bool, device=device)
        ar = torch.arange(L)
        for nu in sorted(by_size):
            ks = by_size[nu]
            units = torch.stack([units_k[k] for k in ks])  # [nk, nu]
            tok_idx = (units[..., None] * L + ar).reshape(len(ks), nu * L).to(device)
            units = units.to(device)
            seq = flat[:, tok_idx].transpose(0, 1).reshape(len(ks) * B, nu * L, D)
            kpm = (~present[:, units]).transpose(0, 1).repeat_interleave(L, dim=-1).reshape(len(ks) * B, nu * L)
            out, feats = self.fusion(seq, kpm, return_layers if capture in ks else None)
            z = self.fusion.pool(out, kpm, self.pool)
            for i, k in enumerate(ks):
                pooled[k] = z[i * B:(i + 1) * B]
                valid[k] = present[:, units[i]].any(1)
            if capture in ks:
                sl = slice(ks.index(capture) * B, (ks.index(capture) + 1) * B)
                captured = {"out": out[sl], "layers": [f[sl] for f in feats], "pooled": z[sl],
                            "tok_idx": tok_idx[ks.index(capture)], "units": units[ks.index(capture)]}
        ref = next((z for z in pooled if z is not None), None)
        if ref is None:
            raise ValueError("no mask has data in this batch")
        pooled = [z if z is not None else torch.zeros_like(ref) for z in pooled]
        return torch.stack(pooled), captured, valid

    def _unit_maps(self, seq_out: torch.Tensor, cap: dict, enc: dict):
        """Fused sequence [B, 1 + N, D] of one mask -> [B, U, L, D] (zero outside kept, present
        units) and the unit validity [B, U]."""
        B, _, D = seq_out.shape
        U, (h, w) = self.n_units, enc["grid"]
        full = seq_out.new_zeros(B, U * h * w, D).index_copy(1, cap["tok_idx"], seq_out[:, 1:])
        kept = torch.zeros(U, dtype=torch.bool, device=seq_out.device)
        kept[cap["units"]] = True
        valid = enc["present"] & kept
        return full.view(B, U, h * w, D) * valid[:, :, None, None].to(full.dtype), valid

    def _aggregate(self, maps: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """[B, U, C, h, w] -> [B, U * C, h, w] (concat, fixed unit order) or [B, C, h, w] (mean)."""
        wts = valid.to(maps.dtype)[:, :, None, None, None]
        if self.group_agg == "concat":
            return (maps * wts).flatten(1, 2)
        return (maps * wts).sum(1) / wts.sum(1).clamp(min=1)

    def _stem_module(self, stream: str, season: int = 0) -> nn.Module:
        m = self.stems[stream]
        return m[season] if self.stem_sharing == "per_season" else m

    def _by_season(self, module: nn.Module, seasons: torch.Tensor, x: torch.Tensor, band_mask=None,
                   is_stem: bool = False):
        """Apply a shared module, or route each frame of `x` to the copy of its season (per_season).

        Returns what the module returns (a tensor, or a list of level tensors for stems)."""
        def call(m, xs, bm):
            return m(xs, band_mask=bm) if is_stem else m(xs)

        if self.stem_sharing == "shared":
            return call(module, x, band_mask)
        outs, single = None, False
        for k in range(N_SLOTS):
            sel = (seasons == k).nonzero().squeeze(1)
            if sel.numel() == 0:
                continue
            res = call(module[k], x[sel], None if band_mask is None else band_mask[sel])
            single = isinstance(res, torch.Tensor)
            res = [res] if single else list(res)
            if outs is None:
                outs = [r.new_zeros((x.shape[0],) + tuple(r.shape[1:])) for r in res]
            outs = [o.index_copy(0, sel, r) for o, r in zip(outs, res)]
        return outs[0] if single else outs

    def _aggregate_levels(self, maps: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Stem levels [B, N_SLOTS * S, C, h, w] -> concat: every (season, sensor) map on channels;
        mean: average over the seasons present, separately per sensor, then sensors on channels."""
        wts = valid.to(maps.dtype)[:, :, None, None, None]
        if self.group_agg == "concat":
            return (maps * wts).flatten(1, 2)
        S = len(self.streams)
        B, _, C, h, w = maps.shape
        total = (maps * wts).view(B, N_SLOTS, S, C, h, w).sum(1)
        count = wts.view(B, N_SLOTS, S, 1, 1, 1).sum(1).clamp(min=1)
        return (total / count).flatten(1, 2)

    def _token_map(self, seq_out: torch.Tensor, cap: dict, enc: dict) -> torch.Tensor:
        maps, valid = self._unit_maps(seq_out, cap, enc)
        (h, w), (B, U, _, D) = enc["grid"], maps.shape
        return self._aggregate(maps.view(B, U, h, w, D).permute(0, 1, 4, 2, 3), valid)

    def _tokens_dict(self, cap: dict, enc: dict) -> dict:
        maps, valid = self._unit_maps(cap["out"], cap, enc)
        B, U, L, D = maps.shape
        gu = self.group_units
        gvalid = valid[:, gu]  # [B, G, units per group]
        return {"tokens": maps[:, gu].reshape(B, self.n_groups, gu.shape[1] * L, D),
                "present": gvalid.any(-1), "token_valid": gvalid.repeat_interleave(L, dim=-1),
                "grid": enc["grid"], "pooled": cap["pooled"]}

    def forward(self, x: dict, masks=None, out: str = "pooled"):
        """`out="tokens"` also returns `token_valid` [B, G, L_g] and the mask's `pooled` [B, D].
        `out="pooled+valid"` returns (pooled [K, B, D], validity [K, B]).
        `out="pooled+tokens"` runs the masks once and returns the tokens dict of the full mask (or
        of masks[0] if the full mask is absent) with `pooled` [K, B, D] and its `mask_index`.
        """
        if out not in OUT_MODES:
            raise ValueError(f"out must be one of {OUT_MODES}, got {out!r}")
        masks = self._as_masks(masks)
        if out == "pooled":
            return self._fuse(self.encode(x), masks)[0]
        if out == "pooled+valid":
            pooled, _, valid = self._fuse(self.encode(x), masks)
            return pooled, valid
        if out == "pooled+tokens":
            full = masks.all(1).nonzero()
            capture = int(full[0]) if full.numel() else 0
            enc = self.encode(x)
            pooled, cap, _ = self._fuse(enc, masks, capture=capture)
            return {**self._tokens_dict(cap, enc), "pooled": pooled, "mask_index": capture}
        mask = masks[:1]
        if out == "tokens":
            enc = self.encode(x)
            return self._tokens_dict(self._fuse(enc, mask, capture=0)[1], enc)
        hybrid = self.pyramid_source == "hybrid"
        enc = self.encode(x, keep_levels=hybrid)
        _, cap, _ = self._fuse(enc, mask, capture=0, return_layers=None if hybrid else self.pyramid_layers)
        if not hybrid:
            return [self._token_map(f, cap, enc) for f in cap["layers"]]
        device = enc["level_present"].device
        S = len(self.streams)
        if self.units_per_slot == S:  # tokens: stem level slot * S + stream is unit slot * S + sensor
            kept = torch.zeros(N_SLOTS * S, dtype=torch.bool, device=device)
            kept[cap["units"]] = True
        else:  # one unit per slot: keep every stream of the kept slots
            kept_slots = torch.zeros(N_SLOTS, dtype=torch.bool, device=device)
            kept_slots[self.unit_slot[cap["units"]]] = True
            kept = kept_slots[torch.arange(N_SLOTS * S, device=device) // S]
        valid = enc["level_present"] & kept
        return ([self._aggregate_levels(enc["levels"][i], valid) for i in self.stem_pyramid]
                + [self._token_map(cap["out"], cap, enc)])

    def load_pretrained(self, path: str, logger=None, prefix: str | None = None) -> dict:
        """Load matching weights from a checkpoint (raw state dict, or under "model"/"state_dict"/
        "encoder") and report what did not match.

        `prefix` selects keys (e.g. "model."); by default the leading prefix that matches most of
        this model's keys is used. Keys outside it are ignored; tensors with a different shape are
        skipped. Returns {"loaded", "missing", "unexpected", "shape_mismatch", "ignored", "prefix"}.
        """
        logger = logger or log
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt
        for key in ("model", "state_dict", "encoder"):
            if isinstance(sd, dict) and isinstance(sd.get(key), dict):
                sd = sd[key]
                break
        own = self.state_dict()
        if prefix is None:
            prefix = self._best_prefix(sd.keys(), own.keys())
        selected = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        load, unexpected, mismatch = {}, [], []
        for k, v in selected.items():
            if k not in own:
                unexpected.append(k)
            elif tuple(own[k].shape) != tuple(v.shape):
                mismatch.append((k, tuple(v.shape), tuple(own[k].shape)))
            else:
                load[k] = v
        self.load_state_dict(load, strict=False)
        missing = [k for k in own if k not in selected]
        summary = {"loaded": len(load), "missing": missing, "unexpected": unexpected,
                   "shape_mismatch": mismatch, "ignored": len(sd) - len(selected), "prefix": prefix}
        logger.info(f"load_pretrained({path}): {len(load)}/{len(own)} tensors loaded, prefix {prefix!r}, "
                    f"{len(missing)} missing, {len(unexpected)} unexpected, {len(mismatch)} shape "
                    f"mismatches, {summary['ignored']} ignored")
        for k, src, dst in mismatch:
            logger.warning(f"  shape mismatch {k}: checkpoint {src} vs model {dst}")
        if missing:
            logger.info(f"  missing: {missing}")
        if unexpected:
            logger.info(f"  unexpected: {unexpected}")
        return summary

    @staticmethod
    def _best_prefix(ckpt_keys, own_keys) -> str:
        own = set(own_keys)
        votes = {"": 0}
        for k in ckpt_keys:
            parts = k.split(".")
            for i in range(len(parts)):
                if ".".join(parts[i:]) in own:
                    p = ".".join(parts[:i]) + ("." if i else "")
                    votes[p] = votes.get(p, 0) + 1
                    break
        return max(votes.items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
