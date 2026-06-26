"""
自包含的 LAM Encoder (只包含 video encoder + latent action 生成)
依赖: torch, einops
不需要 import starVLA 任何模块

用法:
    model = LAMEncoder(model_dim=1024, latent_dim=64, patch_size=16, enc_blocks=24, num_heads=16)
    model.load_ckpt("path/to/checkpoint.pt")  # 自动处理 lam. 前缀
    model.eval()
    with torch.no_grad():
        z_rep = model.encode(videos)  # videos: [B, T, H, W, C], 值域 [0,1]
"""

import math
import torch
import torch.nn as nn
from torch import Tensor, einsum
from einops import rearrange, repeat


# ===================== 基础组件 =====================

def patchify(videos: Tensor, size: int) -> Tensor:
    """[B, T, H, W, C] -> [B, T, num_patches, size*size*C]"""
    B, T, H, W, C = videos.shape
    videos = videos[:, :, :H - (H % size), :W - (W % size), :]
    x = rearrange(videos, "b t (hn hp) (wn wp) c -> b t (hn wn) (hp wp c)", hp=size, wp=size)
    return x


class PositionalEncoding(nn.Module):
    def __init__(self, model_dim: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, model_dim)
        position = torch.arange(0, max_len).float().unsqueeze(1)
        exponent = torch.arange(0, model_dim, 2).float() * -(math.log(10000.0) / model_dim)
        div_term = torch.exp(exponent)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pos_enc", pe, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.pos_enc[:x.shape[2]].to(x.device)


def rotate_half(x) -> Tensor:
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


def apply_rotary_emb(freqs, t, start_index=0, scale=1.0, seq_dim=-2):
    dtype = t.dtype
    if t.ndim == 3:
        seq_len = t.shape[seq_dim]
        freqs = freqs[-seq_len:]
    rot_dim = freqs.shape[-1]
    end_index = start_index + rot_dim
    t_left = t[..., :start_index]
    t_middle = t[..., start_index:end_index]
    t_right = t[..., end_index:]
    t_transformed = (t_middle * freqs.cos() * scale) + (rotate_half(t_middle) * freqs.sin() * scale)
    out = torch.cat([t_left, t_transformed, t_right], dim=-1)
    return out.type(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, theta=10000.0):
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        self.register_buffer("freqs", freqs, persistent=True)
        self.register_buffer("dummy", torch.tensor(0), persistent=False)

    @property
    def device(self):
        return self.dummy.device

    def rotate_queries_or_keys(self, t, freqs, seq_dim=-2, offset=0, scale=None):
        device, seq_len = t.device, t.shape[seq_dim]
        seq = torch.arange(seq_len, device=device, dtype=torch.float32) + offset
        seq_freqs = einsum("n, f -> n f", seq, freqs)
        seq_freqs = repeat(seq_freqs, "... n -> ... (n r)", r=2)
        return apply_rotary_emb(seq_freqs, t, scale=1.0, seq_dim=seq_dim)


class SelfAttention(nn.Module):
    def __init__(self, model_dim, num_heads, dropout=0.0, rot_emb=False):
        super().__init__()
        inner_dim = model_dim // num_heads
        self.scale = inner_dim ** -0.5
        self.heads = num_heads
        self.to_q = nn.Linear(model_dim, model_dim, bias=False)
        self.to_k = nn.Linear(model_dim, model_dim, bias=False)
        self.to_v = nn.Linear(model_dim, model_dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(model_dim, model_dim), nn.Dropout(dropout))
        self.rot_emb = rot_emb
        if rot_emb:
            self.rotary_embedding = RotaryEmbedding(dim=inner_dim)

    def forward(self, x, is_causal=False):
        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), (q, k, v))
        if self.rot_emb:
            q = self.rotary_embedding.rotate_queries_or_keys(q, self.rotary_embedding.freqs)
            k = self.rotary_embedding.rotate_queries_or_keys(k, self.rotary_embedding.freqs)
            q, k = map(lambda t: t.contiguous(), (q, k))
        L, S = q.shape[-2], k.shape[-2]
        attn_bias = torch.zeros(L, S, dtype=q.dtype, device=q.device)
        if is_causal:
            temp_mask = torch.ones(L, S, dtype=torch.bool, device=q.device).tril(diagonal=0)
            attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        attn_weight = (q @ k.transpose(-2, -1)) * self.scale + attn_bias
        attn_weight = torch.softmax(attn_weight, dim=-1)
        out = attn_weight @ v
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class SpatioTemporalBlock(nn.Module):
    def __init__(self, model_dim, num_heads, dropout=0.0):
        super().__init__()
        self.spatial_attn = SelfAttention(model_dim, num_heads, dropout=dropout)
        self.temporal_attn = SelfAttention(model_dim, num_heads, dropout=dropout, rot_emb=True)
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, model_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 4, model_dim),
        )
        self.norm1 = nn.LayerNorm(model_dim)
        self.norm2 = nn.LayerNorm(model_dim)
        self.norm3 = nn.LayerNorm(model_dim)

    def forward(self, x, causal_temporal=False):
        t_len = x.shape[1]
        # Spatial attention
        x_spatial = rearrange(x, "b t s e -> (b t) s e")
        x = x + rearrange(self.spatial_attn(self.norm1(x_spatial)), "(b t) s e -> b t s e", t=t_len)
        # Temporal attention
        x_temporal = rearrange(x, "b t s e -> (b s) t e")
        x = x + rearrange(
            self.temporal_attn(self.norm2(x_temporal), is_causal=causal_temporal),
            "(b s) t e -> b t s e", s=x.shape[2]
        )
        # FFN
        x = x + self.ffn(self.norm3(x))
        return x


class SpatioTemporalTransformer(nn.Module):
    def __init__(self, in_dim, model_dim, out_dim, num_blocks, num_heads, dropout=0.0, causal_temporal=False):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, model_dim),
            nn.LayerNorm(model_dim),
        )
        self.pos_enc = PositionalEncoding(model_dim)
        self.transformer_blocks = nn.ModuleList([
            SpatioTemporalBlock(model_dim, num_heads, dropout) for _ in range(num_blocks)
        ])
        self.out = nn.Linear(model_dim, out_dim)
        self.causal_temporal = causal_temporal

    def forward(self, x):
        x = self.ffn(x)
        x = self.pos_enc(x)
        for block in self.transformer_blocks:
            x = block(x, self.causal_temporal)
        x = self.out(x)
        return x  # [B, T, N, E]


# ===================== LAM Encoder Only =====================

class LAMEncoder(nn.Module):
    """
    轻量 LAM Encoder: 只包含 video encoder + latent action 生成
    不需要 decoder, 不需要 starVLA 依赖

    用法:
        model = LAMEncoder(model_dim=1024, latent_dim=64, patch_size=16, enc_blocks=24, num_heads=16)
        model.load_ckpt("path/to/checkpoint.pt")   # 自动处理 lam. 前缀

        videos: [B, T, H, W, C]  # channel-last, 值域 [0,1]
        z_rep, z_mu, z_var = model(videos, is_training=False)
    """

    def __init__(
        self,
        in_dim: int = 3,
        model_dim: int = 1024,
        latent_dim: int = 64,
        patch_size: int = 16,
        enc_blocks: int = 24,
        num_heads: int = 16,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.model_dim = model_dim
        self.latent_dim = latent_dim
        self.patch_size = patch_size
        patch_token_dim = in_dim * patch_size ** 2

        # Learnable query token (like ViT [CLS])
        self.action_prompt = nn.Parameter(torch.empty(1, 1, 1, patch_token_dim))
        nn.init.uniform_(self.action_prompt, a=-1, b=1)

        # Spatio-temporal encoder
        self.encoder = SpatioTemporalTransformer(
            in_dim=patch_token_dim,
            model_dim=model_dim,
            out_dim=model_dim,
            num_blocks=enc_blocks,
            num_heads=num_heads,
            dropout=dropout,
        )

        # VAE head: model_dim -> [mu | log_var]
        self.fc = nn.Linear(model_dim, latent_dim * 2)

    def forward(self, videos: Tensor, is_training: bool = True):
        """
        Args:
            videos: [B, T, H, W, C]  channel-last, 值域 [0,1]
            is_training: True 时加噪声重参数化, False 时直接用 mu
        Returns:
            z_rep: [B, T-1, 1, latent_dim]  重参数化后的 latent
            z_mu:  [B*(T-1), latent_dim]    均值
            z_var: [B*(T-1), latent_dim]    对数方差
        """
        B, T = videos.shape[:2]

        # Patchify
        patches = patchify(videos, self.patch_size)  # [B, T, N, patch_dim]

        # Prepend learnable action_prompt token
        action_pad = self.action_prompt.expand(B, T, -1, -1)  # [B, T, 1, patch_dim]
        padded = torch.cat([action_pad, patches], dim=2)       # [B, T, 1+N, patch_dim]

        # Encode
        z = self.encoder(padded)  # [B, T, 1+N, model_dim]

        # Extract action_prompt output from all future frames (skip frame 0)
        z = z[:, 1:, 0]  # [B, T-1, 1, model_dim]

        # VAE moments
        z = z.reshape(B * (T - 1), self.model_dim)
        moments = self.fc(z)
        z_mu, z_var = torch.chunk(moments, 2, dim=1)

        # Reparameterization
        if not is_training:
            z_rep = z_mu
        else:
            z_rep = z_mu + torch.randn_like(z_var) * torch.exp(0.5 * z_var)
        z_rep = z_rep.reshape(B, T - 1, 1, self.latent_dim)

        return z_rep, z_mu, z_var

    def encode(self, videos: Tensor) -> Tensor:
        """
        便捷接口: 推理时只返回 z_rep
        Args:
            videos: [B, T, H, W, C]
        Returns:
            z_rep: [B, T-1, 1, latent_dim]
        """
        z_rep, _, _ = self.forward(videos, is_training=False)
        return z_rep

    def load_ckpt(self, ckpt_path: str, strict: bool = True):
        """
        从 starVLA 训练 checkpoint 加载权重
        自动处理:
          1. Lightning checkpoint (嵌套 "state_dict")
          2. "lam." 前缀 (AdaWorld_vae 用 self.lam 包装)
          3. 只加载 encoder 相关 key (action_prompt, encoder, fc)
        """
        ckpt = torch.load(ckpt_path, map_location="cpu")

        # 兼容 Lightning 格式
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
            print("Detected Lightning-style checkpoint")
        else:
            state_dict = ckpt
            print("Detected raw state_dict checkpoint")

        # 去掉 "lam." 前缀 + 只保留 encoder 相关 key
        filtered = {}
        for k, v in state_dict.items():
            if k.startswith("lam."):
                bare_key = k[4:]
                if bare_key.startswith(("action_prompt", "encoder.", "fc.")):
                    filtered[bare_key] = v
            else:
                if k.startswith(("action_prompt", "encoder.", "fc.")):
                    filtered[k] = v

        missing, unexpected = self.load_state_dict(filtered, strict=strict)
        print(f"Loaded {len(filtered)} keys from {ckpt_path}")
        print(f"  Missing: {len(missing)}, Unexpected: {len(unexpected)}")
        if missing:
            print(f"  Missing keys: {missing}")
        if unexpected:
            print(f"  Unexpected keys: {unexpected}")

        # ---- 验证参数确实加载进来了 ----
        self._verify_weights(filtered)
        return self

    def _verify_weights(self, loaded_state_dict: dict):
        """抽样验证权重确实从 checkpoint 加载到了模型参数中"""
        own_state = self.state_dict()
        matched = 0
        mismatched = 0
        keys_to_check = []

        # 抽几个关键层的 key 来验证
        important_layers = ["action_prompt", "fc.weight", "fc.bias",
                            "encoder.ffn.1.weight", "encoder.out.weight",
                            "encoder.transformer_blocks.0.spatial_attn.to_q.weight",
                            "encoder.transformer_blocks.0.temporal_attn.to_q.weight",
                            "encoder.transformer_blocks.23.spatial_attn.to_q.weight",
                            "encoder.transformer_blocks.23.temporal_attn.to_q.weight"]
        for key in important_layers:
            if key in loaded_state_dict and key in own_state:
                keys_to_check.append(key)

        print(f"\n  Verifying {len(keys_to_check)} key parameter(s):")
        for key in keys_to_check:
            ckpt_val = loaded_state_dict[key]
            model_val = own_state[key]
            if torch.equal(ckpt_val, model_val):
                matched += 1
                print(f"    [OK] {key}: shapes={list(ckpt_val.shape)}, values match")
            else:
                mismatched += 1
                max_diff = (ckpt_val.float() - model_val.float()).abs().max().item()
                print(f"    [FAIL] {key}: max diff={max_diff:.6e}")

        if matched == len(keys_to_check):
            print(f"  All {matched}/{len(keys_to_check)} verified. Weights loaded successfully!")
        else:
            print(f"  WARNING: {matched}/{len(keys_to_check)} matched, {mismatched} mismatched.")


