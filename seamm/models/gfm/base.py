"""Reference foundation models (frozen) behind the downstream encoder interface of SeasonalMM.

`forward(x, masks=None, out=...)` reads the model-input dict x (frames[sensor] [B, C, T, H, W], slot,
doy, days, lat, lon) and returns, for out="features", a list of maps [B, C_l, h_l, w_l] described by
`output_dims` and `neck_scales`, and for out="pooled" a tensor [1, B, width] (one mask, as SeasonalMM).
Single-date models need T == 1: the per-date decoder feeds them one date at a time and aggregates
over time with an L-TAE. Models with `native_temporal = True` read the whole series; padded frames
have slot -1.
"""

import logging
import os

import torch
import torch.nn as nn

log = logging.getLogger(__name__)
OUT_MODES = ("features", "pooled")


def load_matching(module: nn.Module, state_dict: dict, path: str, logger=None) -> dict:
    """Load the tensors of `state_dict` whose name and shape match `module`; report the rest."""
    logger = logger or log
    own = module.state_dict()
    load, unexpected, mismatch = {}, [], []
    for k, v in state_dict.items():
        if k not in own:
            unexpected.append(k)
        elif tuple(own[k].shape) != tuple(v.shape):
            mismatch.append((k, tuple(v.shape), tuple(own[k].shape)))
        else:
            load[k] = v
    module.load_state_dict(load, strict=False)
    missing = [k for k in own if k not in load]
    summary = {"loaded": len(load), "missing": missing, "unexpected": unexpected, "shape_mismatch": mismatch}
    logger.info(f"load_pretrained({path}): {len(load)}/{len(own)} tensors loaded, {len(missing)} missing, "
                f"{len(unexpected)} unexpected, {len(mismatch)} shape mismatches")
    for k, src, dst in mismatch:
        logger.warning(f"  shape mismatch {k}: checkpoint {src} vs model {dst}")
    if missing:
        logger.warning(f"  missing: {missing}")
    if unexpected:
        logger.info(f"  unexpected: {unexpected[:20]}{' ...' if len(unexpected) > 20 else ''}")
    return summary


class GFMEncoder(nn.Module):
    """Subclasses set `output_dims`, `neck_scales` and `width`, implement `features(x)`, `pooled(x)`
    and `load_pretrained(path, logger)`, and call `self.init_weights()` at the end of `__init__`."""

    native_temporal = False
    group_names = ("all",)

    def __init__(self, input_bands: dict, input_size: int | None = None, weights: str | None = None):
        super().__init__()
        self.input_bands = {s: list(b) for s, b in input_bands.items()}
        self.input_size = input_size
        self.weights = weights
        self.weights_loaded = False

    def init_weights(self, logger=None) -> None:
        if not self.weights:
            return
        if not os.path.isfile(self.weights):
            raise FileNotFoundError(f"{self.weights} does not exist: fetch it with tools/download_weights.py")
        self.load_pretrained(self.weights, logger)
        self.weights_loaded = True

    def load_pretrained(self, path: str, logger=None) -> dict:
        raise NotImplementedError

    def freeze(self, frozen: bool = True) -> None:
        for p in self.parameters():
            p.requires_grad_(not frozen)

    def single_date(self, x: dict) -> dict:
        """frames[sensor] [B, C, 1, H, W] -> [B, C, H, W] for the sensors in input_bands."""
        out = {}
        for s in self.input_bands:
            f = x["frames"].get(s)
            if f is None:
                continue
            if f.shape[2] != 1:
                raise ValueError(f"{type(self).__name__} encodes one date at a time, got T={f.shape[2]} "
                                 f"for {s}: use the per-date decoder")
            out[s] = f[:, :, 0]
        return out

    def features(self, x: dict) -> list:
        raise NotImplementedError

    def pooled(self, x: dict) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: dict, masks=None, out: str = "features"):
        if out == "features":
            return self.features(x)
        if out == "pooled":
            return self.pooled(x).unsqueeze(0)
        raise ValueError(f"out must be one of {OUT_MODES}, got {out!r}")
