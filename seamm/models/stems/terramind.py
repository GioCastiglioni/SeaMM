"""Frozen TerraMind v1 encoder as a stem: of one sensor (every S2L2A or S1GRD frame encoded alone) or of both
(sensor_fusion='concat': the S2L2A and S1GRD frames of a season in one pass)."""

import logging

import torch
import torch.nn as nn

from seamm.models.gfm.terramind import PATCH, S1_BANDS, S2_BANDS, TerraMind

SENSOR_BANDS = {"optical": S2_BANDS, "sar": S1_BANDS}

log = logging.getLogger(__name__)


class TerraMindStem(nn.Module):
    """Levels: the tokens after blocks `output_layers` as [N, D, H/16, W/16], the last one after the final norm
    (the one the fusion reads). With bands S2 + S1 both sensors of a frame go through one pass and each level holds
    the S2 and the S1 tokens on channels [S2 | S1] (2D, no averaging); a sensor whose bands are all flagged absent
    in `band_mask` is left out of the pass and its channels are 0. The encoder is frozen: it runs in eval mode
    under no_grad and is not a registered submodule, so it stays out of parameters(), state_dict(), train()/eval()
    and the model's freeze(), and is rebuilt from `weights`. `pyramid_levels` (indices into the levels) and `neck_scales` (those levels, then the
    fusion output) describe the hybrid dense pyramid."""

    frozen_backbone = True

    def __init__(self, bands, input_size: int = 224, weights: str | None = None, size: str = "base",
                 output_layers=(3, 5, 7, 11), pyramid_levels=(0, 1, 2), neck_scales=(4, 2, 1, 0.5),
                 missing_bands: str = "zero", allow_random: bool = False, **dims):
        super().__init__()
        self.bands = list(bands)
        layouts = {tuple(S2_BANDS): ["optical"], tuple(S1_BANDS): ["sar"], tuple(S2_BANDS + S1_BANDS): ["optical", "sar"]}
        if tuple(self.bands) not in layouts:
            raise ValueError(f"the TerraMind stem reads exactly {S2_BANDS}, {S1_BANDS} or both in that order (set "
                             f"model.input_bands to TerraMind's bands; BandPadding fills the absent ones), "
                             f"got {self.bands}")
        self.sensors = layouts[tuple(self.bands)]
        if missing_bands != "zero":
            raise ValueError("the frozen TerraMind stem supports missing_bands='zero' only")
        if weights is None and not allow_random:
            raise ValueError("the TerraMind stem needs `weights` (allow_random=True only for tests)")
        encoder = TerraMind({s: SENSOR_BANDS[s] for s in self.sensors}, input_size=input_size, weights=weights,
                            size=size, output_layers=list(output_layers), neck_scales=None, **dims)
        encoder.eval()
        encoder.requires_grad_(False)
        self._encoder = [encoder]
        self.out_channels = [encoder.width * len(self.sensors)] * len(encoder.output_layers)
        self.pyramid_levels = [int(i) for i in pyramid_levels]
        self.neck_scales = None if neck_scales is None else [float(s) for s in neck_scales]
        if any(not 0 <= i < len(self.out_channels) for i in self.pyramid_levels):
            raise ValueError(f"pyramid_levels {self.pyramid_levels} out of range for {len(self.out_channels)} levels")
        if self.neck_scales is not None and len(self.neck_scales) != len(self.pyramid_levels) + 1:
            raise ValueError("neck_scales needs one scale per pyramid level plus one for the fusion output")
        n = sum(p.numel() for p in encoder.parameters())
        log.info(f"TerraMind stem ({'+'.join(self.sensors)}): {n / 1e6:.1f}M frozen parameters, outside the state dict")

    @property
    def encoder(self) -> TerraMind:
        return self._encoder[0]

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        self.encoder._apply(fn, recurse)
        return self

    def grid_sizes(self, h: int, w: int) -> list[tuple[int, int]]:
        return [(h // PATCH, w // PATCH)] * len(self.out_channels)

    def forward(self, x, bands=None, band_mask=None) -> list:
        if bands is not None and list(bands) != self.bands:
            raise ValueError("the TerraMind stem cannot change its bands at run time")
        with torch.no_grad():
            if len(self.sensors) == 1:
                return self.encoder.features({"frames": {self.sensors[0]: x.unsqueeze(2)}})
            return self._joint(x, band_mask)

    def _joint(self, x, band_mask) -> list:
        parts = torch.split(x, [len(SENSOR_BANDS[s]) for s in self.sensors], dim=1)
        if band_mask is None:
            present = torch.ones(x.shape[0], len(parts), dtype=torch.bool, device=x.device)
        else:
            bm = band_mask.to(x.device).bool()
            present = torch.stack([m.any(1) for m in torch.split(bm, [p.shape[1] for p in parts], dim=1)], dim=1)
        if bool(present.all()):
            feats = self.encoder.modality_features({"frames": {s: p.unsqueeze(2) for s, p in zip(self.sensors, parts)}})
            return [torch.cat([feats[s][i] for s in self.sensors], dim=1) for i in range(len(self.out_channels))]
        D, out = self.encoder.width, None
        for pattern in present.unique(dim=0):
            if not bool(pattern.any()):
                continue
            sel = (present == pattern).all(1).nonzero().squeeze(1)
            feats = self.encoder.modality_features({"frames": {
                s: p[sel].unsqueeze(2) for s, p, keep in zip(self.sensors, parts, pattern.tolist()) if keep}})
            if out is None:
                ref = next(iter(feats.values()))
                out = [r.new_zeros((x.shape[0], c) + tuple(r.shape[2:])) for r, c in zip(ref, self.out_channels)]
            for k, s in enumerate(self.sensors):
                for o, f in zip(out, feats.get(s, ())):
                    o[sel, k * D:(k + 1) * D] = f
        return out
