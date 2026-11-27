"""Fixed 2-D sin-cos position embeddings (MAE convention)."""

import torch
import torch.nn.functional as F


def sincos_1d(embed_dim: int, pos: torch.Tensor) -> torch.Tensor:
    """[M] positions -> [M, embed_dim] = [sin(pos * omega), cos(pos * omega)]."""
    assert embed_dim % 2 == 0
    omega = torch.arange(embed_dim // 2, dtype=torch.float64) / (embed_dim / 2.0)
    omega = 1.0 / 10000 ** omega
    out = pos.reshape(-1).double()[:, None] * omega[None]
    return torch.cat([out.sin(), out.cos()], dim=1)


def sincos_2d(embed_dim: int, grid_h: int, grid_w: int | None = None, cls_token: bool = False) -> torch.Tensor:
    """[(1 +) grid_h * grid_w, embed_dim] float32, tokens in row-major order (PatchEmbed order).

    Same values as MAE's get_2d_sincos_pos_embed for a square grid: the first half of the channels
    encodes the column index, the second half the row index. The CLS slot (if any) is zero.
    """
    assert embed_dim % 4 == 0, "2-D sin-cos needs embed_dim divisible by 4"
    grid_w = grid_h if grid_w is None else grid_w
    cols, rows = torch.meshgrid(torch.arange(grid_w, dtype=torch.float64),
                                torch.arange(grid_h, dtype=torch.float64), indexing="xy")
    emb = torch.cat([sincos_1d(embed_dim // 2, cols), sincos_1d(embed_dim // 2, rows)], dim=1)
    if cls_token:
        emb = torch.cat([torch.zeros(1, embed_dim, dtype=emb.dtype), emb], dim=0)
    return emb.float()


def resample_pos_embed(pos_embed: torch.Tensor, new_hw: tuple[int, int], old_hw: tuple[int, int],
                       num_prefix: int = 1) -> torch.Tensor:
    """Bicubic resampling of [1, num_prefix + h*w, D] to a new grid (prefix tokens kept)."""
    if tuple(new_hw) == tuple(old_hw):
        return pos_embed
    prefix, grid = pos_embed[:, :num_prefix], pos_embed[:, num_prefix:]
    D = grid.shape[-1]
    grid = grid.reshape(1, old_hw[0], old_hw[1], D).permute(0, 3, 1, 2).float()
    grid = F.interpolate(grid, size=tuple(new_hw), mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, new_hw[0] * new_hw[1], D).to(pos_embed.dtype)
    return torch.cat([prefix, grid], dim=1)
