"""Group subsets (masks) used by the multi-mask objective (docs/ARCHITECTURE.md, 3.1)."""

from functools import lru_cache
from itertools import combinations

import torch
from omegaconf import DictConfig, ListConfig, OmegaConf

from seamm.constants import SEASON_ABBR, SEASONS
from seamm.methods.base import derive_seed

STRATEGIES = ("comm", "all", "sampled", "explicit")
_MASK_SALT = 0x4D41534B  # "MASK"


def _plain(v):
    return OmegaConf.to_container(v, resolve=True) if isinstance(v, (DictConfig, ListConfig)) else v


@lru_cache(maxsize=None)
def _subsets(n_groups: int, size: int) -> tuple[tuple[int, ...], ...]:
    return tuple(combinations(range(n_groups), size))


def default_group_names(n_groups: int) -> list[str]:
    return list(SEASONS) if n_groups == len(SEASONS) else [f"g{i}" for i in range(n_groups)]


def display_name(group: str) -> str:
    """Season groups are shown by their abbreviation (V, O, I, P); others by their own name."""
    return SEASON_ABBR[SEASONS.index(group)] if group in SEASONS else str(group)


class MaskSampler:
    """Chooses the group subsets of one step.

    strategy:
      comm     - singletons + full set (CoMM / ReMM, G+1 masks).
      all      - every non-empty subset (2^G - 1 masks), by size then lexicographic.
      sampled  - singletons + `n_extra` random intermediate subsets + full set; drawn from
                 (ctx.seed, ctx.train, ctx.step) only, so every rank gets the same masks.
      explicit - `explicit`: list of subsets, each a list of group names, season abbreviations,
                 indices, or a "V+I" string. The full set is appended when missing.
    The full set is always present (last for the generated strategies) and is the prototype.

    weights: "uniform" (plain mean over masks, as ReMM), "per_size" (every subset size present
    gets the same total weight), a dict {subset size: weight} (e.g. {1: 3, 2: 1, 3: 1, 4: 3}
    emphasises singletons and the full set; sizes not listed get 1), or a list of K floats.
    Non-uniform weights are scaled to sum to K, so the loss stays a weighted mean.
    """

    def __init__(self, strategy: str = "all", n_extra: int = 4, explicit=None,
                 weights="uniform"):
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
        if strategy == "explicit" and not explicit:
            raise ValueError("strategy 'explicit' needs a non-empty `explicit` list")
        weights = _plain(weights)
        if weights is None:
            weights = "uniform"
        if isinstance(weights, str) and weights not in ("uniform", "per_size"):
            raise ValueError(f"weights must be 'uniform', 'per_size', a dict or a list, got {weights!r}")
        if isinstance(weights, dict):
            weights = {int(k): float(v) for k, v in weights.items()}
            if any(v < 0 for v in weights.values()) or not any(v > 0 for v in weights.values()):
                raise ValueError(f"size weights must be >= 0 with at least one > 0, got {weights}")
        self.strategy = strategy
        self.n_extra = int(n_extra or 0)
        self.explicit = _plain(explicit)
        self.weights = weights

    def __repr__(self) -> str:
        return (f"MaskSampler(strategy={self.strategy!r}, n_extra={self.n_extra}, "
                f"weights={self.weights!r})")

    def _resolve(self, entry, group_names: list[str]) -> tuple[int, ...]:
        items = entry.split("+") if isinstance(entry, str) else list(entry)
        alias = {}
        for i, g in enumerate(group_names):
            alias[str(g)] = i
            alias[display_name(g)] = i
        idx = set()
        for it in items:
            if isinstance(it, int):
                i = it
            elif isinstance(it, str) and it.strip() in alias:
                i = alias[it.strip()]
            else:
                raise ValueError(f"unknown group {it!r} in mask {entry!r}; groups: {group_names}")
            if not 0 <= i < len(group_names):
                raise ValueError(f"group index {i} out of range for {len(group_names)} groups")
            idx.add(i)
        if not idx:
            raise ValueError("empty mask in `explicit`")
        return tuple(sorted(idx))

    def subsets(self, n_groups: int, ctx=None, group_names=None) -> list[tuple[int, ...]]:
        G = int(n_groups)
        full = tuple(range(G))
        singles = list(_subsets(G, 1))
        if self.strategy == "comm":
            subs = singles + [full]
        elif self.strategy == "all":
            subs = [s for k in range(1, G + 1) for s in _subsets(G, k)]
        elif self.strategy == "sampled":
            inter = [s for k in range(2, G) for s in _subsets(G, k)]
            n = min(self.n_extra, len(inter))
            extra = []
            if n > 0:
                seed, train, step = ((ctx.seed, ctx.train, ctx.step) if ctx is not None
                                     else (0, True, 0))
                g = torch.Generator().manual_seed(derive_seed(seed, int(train), step, _MASK_SALT))
                pick = torch.randperm(len(inter), generator=g)[:n].sort().values.tolist()
                extra = [inter[i] for i in pick]
            subs = singles + extra + [full]
        else:
            names = list(group_names) if group_names is not None else default_group_names(G)
            if len(names) != G:
                raise ValueError(f"{len(names)} group names for {G} groups")
            subs = [self._resolve(e, names) for e in self.explicit]
            if len(set(subs)) != len(subs):
                raise ValueError(f"duplicate masks in `explicit`: {self.explicit}")
            if full not in subs:
                subs.append(full)
        out, seen = [], set()
        for s in subs:  # G == 1: the singleton is the full set
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out

    def __call__(self, n_groups: int, ctx=None, group_names=None) -> tuple[torch.Tensor, int]:
        """Returns (BoolTensor[K, G] on CPU, index of the full mask)."""
        subs = self.subsets(n_groups, ctx, group_names)
        masks = torch.zeros(len(subs), int(n_groups), dtype=torch.bool)
        for k, s in enumerate(subs):
            masks[k, list(s)] = True
        return masks, subs.index(tuple(range(int(n_groups))))

    @staticmethod
    def names(masks: torch.Tensor, group_names=None) -> list[str]:
        G = masks.shape[1]
        gn = list(group_names) if group_names is not None else default_group_names(G)
        return ["+".join(display_name(gn[i]) for i in torch.nonzero(m).flatten().tolist())
                for m in masks.cpu()]

    def weights_for(self, masks: torch.Tensor) -> list[float] | None:
        """Per-mask loss weights, or None for the plain mean."""
        K = masks.shape[0]
        if self.weights == "uniform":
            return None
        if self.weights == "per_size":
            sizes = masks.sum(1).tolist()
            count = {s: sizes.count(s) for s in set(sizes)}
            w = [1.0 / (len(count) * count[s]) for s in sizes]
        elif isinstance(self.weights, dict):
            w = [self.weights.get(int(s), 1.0) for s in masks.sum(1).tolist()]
            if sum(w) <= 0:
                raise ValueError(f"size weights {self.weights} give zero total weight")
        else:
            w = [float(v) for v in self.weights]
            if len(w) != K:
                raise ValueError(f"{len(w)} mask weights for {K} masks")
        total = sum(w)
        return [K * v / total for v in w]
