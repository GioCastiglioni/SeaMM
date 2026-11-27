"""Pretraining method interface (docs/ARCHITECTURE.md, section 3)."""

from dataclasses import dataclass

import torch
import torch.nn as nn

_MASK64 = (1 << 64) - 1


def derive_seed(*values: int) -> int:
    """Deterministic 63-bit seed from integers (splitmix64 chain), identical in every process."""
    h = 0x9E3779B97F4A7C15
    for v in values:
        h = (h ^ (int(v) & _MASK64)) & _MASK64
        h = (h + 0x9E3779B97F4A7C15) & _MASK64
        z = h
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        h = z ^ (z >> 31)
    return h & ((1 << 63) - 1)


@dataclass
class StepContext:
    """Per-step information shared by the engine and the method.

    `seed` is the run seed and must be identical on every rank. In evaluation the engine passes
    the index of the batch inside the evaluation loop as `step`, so evaluation views and masks
    are the same at every evaluation.
    """

    step: int = 0
    epoch: int = 0
    train: bool = True
    seed: int = 0
    rank: int = 0
    world_size: int = 1

    def generator(self, *salt: int, per_rank: bool = False,
                  device: torch.device | str = "cpu") -> torch.Generator:
        """Generator seeded from (seed, train, step[, rank], *salt)."""
        values = [self.seed, int(self.train), self.step]
        if per_rank:
            values.append(self.rank)
        g = torch.Generator(device=device)
        g.manual_seed(derive_seed(*values, *salt))
        return g


class PretrainMethod(nn.Module):
    """A pretraining objective. Parameters it owns (e.g. extra projectors) live in the method."""

    def setup(self, model: nn.Module) -> None:
        """Build model-dependent modules; called once by PretrainModule before DDP wrapping."""

    def forward(self, model: nn.Module, batch: dict, ctx: StepContext) -> dict:
        """Returns {"loss": scalar, **detached scalars}."""
        raise NotImplementedError

    def on_epoch_start(self, epoch: int, n_epochs: int) -> None:
        pass

    def on_step_end(self, model: nn.Module, ctx: StepContext) -> None:
        pass


class PretrainModule(nn.Module):
    """Model + method; the only module wrapped in DDP."""

    def __init__(self, model: nn.Module, method: PretrainMethod):
        super().__init__()
        self.model = model
        self.method = method
        method.setup(model)

    def forward(self, batch: dict, ctx: StepContext) -> dict:
        return self.method(self.model, batch, ctx)
