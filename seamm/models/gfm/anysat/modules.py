# Adapted from https://github.com/gastruc/AnySat (MIT).
"""AnySat building blocks (release encoder): per-pixel L-TAE projectors, sub-patch transformer, joint blocks.

Module and parameter names follow the original so that the released checkpoint loads key for key.
"""

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

RPE_RATIO = 1.9
RPE_BETA_INT = 3
RPE_BUCKETS = 2 * RPE_BETA_INT + 1 + 1  # euclidean buckets + one for the class token


class PositionalEncoder(nn.Module):
    def __init__(self, d, T=1000, repeat=None):
        super().__init__()
        self.repeat = repeat
        self.register_buffer("denom", torch.pow(T, 2 * (torch.arange(d).float() // 2) / d), persistent=False)

    def forward(self, positions):
        table = positions[:, :, None].float() / self.denom[None, None, :]
        table = torch.stack([torch.sin(table[..., 0::2]), torch.cos(table[..., 1::2])], dim=-1).flatten(-2)
        return table if self.repeat is None else torch.cat([table] * self.repeat, dim=-1)


class MultiHeadAttention(nn.Module):
    """Single learned query per head attending over the dates of one pixel."""

    def __init__(self, n_head, d_k, d_in):
        super().__init__()
        self.n_head, self.d_k, self.d_in = n_head, d_k, d_in
        self.Q = nn.Parameter(torch.randn(n_head, d_k) * math.sqrt(2.0 / d_k))
        self.fc1_k = nn.Linear(d_in, n_head * d_k)

    def forward(self, v):
        n, t, _ = v.shape
        k = self.fc1_k(v).view(n, t, self.n_head, self.d_k)
        attn = torch.einsum("hd,nthd->nht", self.Q, k) / math.sqrt(self.d_k)
        attn = attn.softmax(dim=-1)
        out = torch.einsum("nht,nthc->nhc", attn, v.view(n, t, self.n_head, self.d_in // self.n_head))
        return out.reshape(n, self.d_in)


class LTAE2d(nn.Module):
    """L-TAE applied independently to every pixel: [B, T, C, H, W] -> [B, E, H, W]."""

    def __init__(self, in_channels, n_head, d_k, mlp, dropout, mlp_in, T, in_norm):
        super().__init__()
        mlp_in = [in_channels] + list(mlp_in)
        layers = []
        for i in range(len(mlp_in) - 1):
            layers += [nn.Linear(mlp_in[i], mlp_in[i + 1]), nn.GroupNorm(4, mlp_in[i + 1]), nn.ReLU(), nn.Dropout(dropout)]
        self.inconv = nn.Sequential(*layers)
        self.d_model = mlp_in[-1]
        mlp = [self.d_model] + list(mlp)
        self.positional_encoder = PositionalEncoder(self.d_model // n_head, T=T, repeat=n_head)
        self.attention_heads = MultiHeadAttention(n_head, d_k, self.d_model)
        self.in_norm = nn.GroupNorm(n_head, mlp_in[-1]) if in_norm else nn.Identity()
        self.out_norm = nn.GroupNorm(n_head, mlp[-1])
        layers = []
        for i in range(len(mlp) - 1):
            layers += [nn.Linear(mlp[i], mlp[i + 1]), nn.GroupNorm(4, mlp[i + 1]), nn.ReLU()]
        self.mlp = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, dates):
        b, t, d, h, w = x.shape
        out = x.permute(0, 3, 4, 1, 2).reshape(b * h * w, t, d)
        out = self.inconv(out.reshape(-1, d)).view(b * h * w, t, -1)
        out = self.in_norm(out.permute(0, 2, 1)).permute(0, 2, 1)
        pe = self.positional_encoder(dates)
        out = (out.view(b, h * w, t, -1) + pe[:, None]).view(b * h * w, t, -1)
        out = self.out_norm(self.dropout(self.mlp(self.attention_heads(out))))
        return out.view(b, h, w, -1).permute(0, 3, 1, 2)


class PatchLTAEMulti(nn.Module):
    """L-TAE over the dates of every pixel, then regrouping into patches of scale x scale pixels."""

    def __init__(self, in_channels, n_head, d_k, mlp, dropout, mlp_in, T, in_norm):
        super().__init__()
        self.patch_embed = LTAE2d(in_channels, n_head, d_k, mlp, dropout, mlp_in, T, in_norm)
        self.pad_parameter = nn.Parameter(torch.tensor(0.0), requires_grad=False)

    def forward(self, x, dates, scale, max_rows=None):
        """x [B, T, C, H, W], dates [B, T] -> [B * (H/scale) * (W/scale), scale^2, E].
        max_rows bounds the pixel-date rows of one L-TAE call (image rows are processed in bands)."""
        b, t, _, h, w = x.shape
        band = h if not max_rows else max(1, min(h, int(max_rows) // (b * t * w)))
        out = torch.cat([self.patch_embed(x[..., r:r + band, :], dates) for r in range(0, h, band)], dim=2)
        out = out.unfold(2, scale, scale).unfold(3, scale, scale)
        return out.flatten(2, 3).flatten(3, 4).permute(0, 2, 3, 1).flatten(0, 1)


def pos_embed_1d(embed_dim, pos):
    omega = torch.arange(embed_dim // 2, dtype=torch.float32) / (embed_dim / 2.0)
    out = torch.einsum("m,d->md", pos.reshape(-1), 1.0 / 10000 ** omega)
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


@functools.lru_cache(maxsize=32)
def pos_embed_grid(embed_dim, grid_size, step, cls_token=True):
    """2D sin-cos embedding of a grid_size x grid_size grid whose cells are `step` units apart: [1, 1 + g^2, D]."""
    ar = torch.arange(grid_size, dtype=torch.float32)
    gx, gy = torch.meshgrid(ar, ar, indexing="xy")
    emb = torch.cat([pos_embed_1d(embed_dim // 2, gx * step), pos_embed_1d(embed_dim // 2, gy * step)], dim=1)
    if cls_token:
        emb = torch.cat([torch.zeros(1, embed_dim), emb], dim=0)
    return emb.unsqueeze(0)


@functools.lru_cache(maxsize=32)
def rpe_buckets(height, width):
    """Euclidean iRPE bucket ids of a height x width grid plus a class token: [L + 1, L + 1] (long)."""
    alpha, beta, gamma = RPE_RATIO, 2 * RPE_RATIO, 8 * RPE_RATIO
    rows = torch.arange(height).view(height, 1).repeat(1, width)
    cols = torch.arange(width).view(1, width).repeat(height, 1)
    pos = torch.stack([rows, cols], 2).view(-1, 2)
    dis = (pos[:, None] - pos[None]).square().sum(2).float().sqrt().round()
    far = dis.abs() > alpha
    idx = dis.round().long()
    idx[far] = (torch.sign(dis[far]) * (alpha + torch.log(dis[far].abs() / alpha) / math.log(gamma / alpha)
                                         * (beta - alpha)).round().clip(max=beta)).long()
    idx += RPE_BETA_INT
    full = idx.new_full((idx.shape[0] + 1, idx.shape[1] + 1), RPE_BUCKETS - 1)
    full[1:, 1:] = idx
    return full


class iRPE(nn.Module):
    """Contextual image relative position bias on keys, shared across heads."""

    def __init__(self, head_dim):
        super().__init__()
        self.lookup_table_weight = nn.Parameter(torch.zeros(1, head_dim, RPE_BUCKETS))
        nn.init.trunc_normal_(self.lookup_table_weight, std=0.02)

    def forward(self, q, height):
        """q [B, H, Lq, D] -> bias [B, 1, Lq, Lk] with Lq = Lk = height^2 + 1.

        As in the original without its CUDA extension (the path the released weights run on), the gather
        reads the lookup of head 0 only and that bias is shared by all heads."""
        table = q[:, :1] @ self.lookup_table_weight
        bucket = rpe_buckets(height, height).to(q.device)[: q.shape[2]]
        return torch.gather(table, 3, bucket[None, None].expand(*table.shape[:3], bucket.shape[1]))


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, eps):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class RPEAttention(nn.Module):
    """Self-attention with iRPE on the keys, over [class token + scale x scale sub-patches]."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.rpe_k = iRPE(dim // num_heads)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        q = q * self.scale
        bias = self.rpe_k(q, int(n ** 0.5))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=1.0)
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class BlockTransformer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = RPEAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TransformerMulti(nn.Module):
    """Sub-patch encoder: scale^2 pixel tokens of a patch -> one patch token (class token) and sub-patch tokens."""

    def __init__(self, embed_dim, depth, num_heads, mlp_ratio, input_res):
        super().__init__()
        self.input_res = input_res
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.predictor_blocks = nn.ModuleList(BlockTransformer(embed_dim, num_heads, mlp_ratio) for _ in range(depth))
        self.predictor_norm = nn.LayerNorm(embed_dim)

    def forward_release(self, x, modality, scale, keep_subpatch=False):
        b, _, c = x.shape
        x = torch.cat([self.cls_token.expand(b, -1, -1), x], dim=1)
        res = self.input_res[modality]
        x = x + pos_embed_grid(c, max(1, int(scale * 10 / res)), float(res)).to(x.device)
        for blk in self.predictor_blocks:
            x = blk(x)
        x = self.predictor_norm(x)
        return (x[:, 0], x[:, 1:]) if keep_subpatch else x[:, 0]


class CrossAttention(nn.Module):
    """Learned queries (one per output patch + class token) attending over the tokens of all modalities."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.wk = nn.Linear(dim, dim, bias=True)
        self.wv = nn.Linear(dim, dim, bias=True)
        self.q_learned = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.rpe_k = iRPE(dim // num_heads)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, n_modalities, scale):
        b, n, c = x.shape
        n_out = n // n_modalities + int(n % n_modalities > 0)
        g = int(n_out ** 0.5)
        q = (self.q_learned + pos_embed_grid(c, g, float(scale)).to(x.device)).expand(b, n_out, -1)
        h = self.num_heads
        q = q.reshape(b, n_out, h, c // h).permute(0, 2, 1, 3)
        k = self.wk(x).reshape(b, n, h, c // h).permute(0, 2, 1, 3)
        v = self.wv(x).reshape(b, n, h, c // h).permute(0, 2, 1, 3)
        rpe = self.rpe_k(q, g)
        bias = torch.cat([rpe[..., :1], rpe[..., 1:].repeat(1, 1, 1, n_modalities)], dim=-1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=self.scale)
        return self.proj(out.transpose(1, 2).reshape(b, n_out, c))


class CrossBlockMulti(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, eps):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attn = CrossAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward_release(self, x, n_modalities, scale):
        x = self.attn(self.norm1(x), n_modalities, scale)
        return x + self.mlp(self.norm2(x))


# sensor name -> (AnySat modality, channels, L-TAE input norm, L-TAE dropout)
MODALITIES = {"s2": (10, True, 0.0), "s1-asc": (2, False, 0.2)}
INPUT_RES = {"s2": 10, "s1-asc": 10}


class AnyCore(nn.Module):
    """Release-mode AnySat encoder restricted to the given modalities (hub `AnyModule`)."""

    def __init__(self, modalities, embed_dim=768, depth=6, num_heads=12, mlp_ratio=4.0, ltae_heads=16, ltae_d_k=8,
                 ltae_T=367):
        super().__init__()
        self.embed_dim = embed_dim
        self.modalities = list(modalities)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        for m in self.modalities:
            ch, in_norm, dropout = MODALITIES[m]
            proj = PatchLTAEMulti(ch, ltae_heads, ltae_d_k, [embed_dim], dropout,
                                  [embed_dim // 8, embed_dim // 2, embed_dim, embed_dim * 2, embed_dim], ltae_T, in_norm)
            setattr(self, f"projector_{m}", proj)
        self.spatial_encoder = TransformerMulti(embed_dim, depth, num_heads, mlp_ratio, INPUT_RES)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio, 1e-6) for _ in range(depth)]
                                    + [CrossBlockMulti(embed_dim, num_heads, mlp_ratio, 1e-6)])

    def forward(self, frames, dates, scale, layers=(), subpatch_modality=None, max_rows=None):
        """frames[m] [B, T_m, C_m, H, W], dates[m] [B, T_m] for the modalities in `frames` (square images).

        Returns a dict: cls [B, D] and patches [B, N, D] (final fused tokens), layers (list of [B, N, D],
        modality-averaged output of the requested joint blocks) and subpatches [B, N, scale^2, D] (or None)."""
        mods = list(frames)
        b, _, _, h, w = frames[mods[0]].shape
        if h != w or h % scale:
            raise ValueError(f"images must be square with a side divisible by the patch scale {scale}, got {h}x{w}")
        g = h // scale
        c = self.embed_dim
        pos = pos_embed_grid(c, g, float(scale)).to(frames[mods[0]].device)
        tokens, subs = [], None
        for m in mods:
            tok = getattr(self, f"projector_{m}")(frames[m], dates[m], scale, max_rows)
            if m == subpatch_modality:
                cls_m, sub = self.spatial_encoder.forward_release(tok, m, scale, keep_subpatch=True)
                subs = sub.view(b, g * g, scale * scale, c)
            else:
                cls_m = self.spatial_encoder.forward_release(tok, m, scale)
            tokens.append(cls_m.view(b, g * g, c) + pos[:, 1:])
        x = torch.cat([(self.cls_token + pos[:, :1]).expand(b, -1, -1)] + tokens, dim=1)
        inter = []
        for i, blk in enumerate(self.blocks[:-1]):
            x = blk(x)
            if i in layers:
                inter.append(x[:, 1:].view(b, len(mods), g * g, c).mean(1))
        x = self.blocks[-1].forward_release(x, len(mods), scale)
        return {"cls": x[:, 0], "patches": x[:, 1:], "layers": inter, "subpatches": subs}
