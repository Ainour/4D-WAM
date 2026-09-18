"""
PerceiverResampler for compressing VGGT spatial features.
Based on OpenFlamingo's PerceiverResampler in helpers.py.

Compresses N_spatial (~1036) tokens to num_latents (e.g., 64) tokens
before feeding into SpatialDiT and MoT mixed attention.
"""

import torch
import torch.nn as nn
from einops import rearrange, repeat


def FeedForward(dim, mult=4):
    inner_dim = int(dim * mult)
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, inner_dim, bias=False),
        nn.GELU(),
        nn.Linear(inner_dim, dim, bias=False),
    )


class PerceiverAttention(nn.Module):
    """Cross-attention from latents (Q) to spatial features (KV)."""

    def __init__(self, *, dim, dim_head=64, heads=8):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        self.dim_head = dim_head
        inner_dim = dim_head * heads

        self.norm_media = nn.LayerNorm(dim)
        self.norm_latents = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x, latents, return_attn: bool = False):
        """
        Args:
            x: spatial features, shape [B, N, D]
            latents: learnable latent queries, shape [B, M, D]
            return_attn: if True, also return head-averaged attn [B, M, N]
        Returns:
            shape [B, M, D]  (and optionally attn [B, M, N])
        """
        x = self.norm_media(x)
        latents = self.norm_latents(latents)

        h = self.heads

        q = self.to_q(latents)                       # [B, M, H*Dh]
        k, v = self.to_kv(x).chunk(2, dim=-1)         # each [B, N, H*Dh]

        q = rearrange(q, "b m (h d) -> b h m d", h=h)   # [B, H, M, Dh]
        k = rearrange(k, "b n (h d) -> b h n d", h=h)
        v = rearrange(v, "b n (h d) -> b h n d", h=h)

        q = q * self.scale

        sim = torch.einsum("b h m d, b h n d -> b h m n", q, k)
        sim = sim - sim.amax(dim=-1, keepdim=True).detach()
        attn = sim.softmax(dim=-1)

        out = torch.einsum("b h m n, b h n d -> b h m d", attn, v)
        out = rearrange(out, "b h m d -> b m (h d)")
        out = self.to_out(out)
        if return_attn:
            return out, attn.mean(dim=1)
        return out


class SpatialPerceiverResampler(nn.Module):
    """
    Compresses VGGT spatial features from N tokens to num_latents tokens
    using a Perceiver-style cross-attention with learnable latent queries.

    The output can then be fed into SpatialDiT (which expects fewer tokens),
    reducing the cost of MoT mixed attention significantly.
    """

    def __init__(
        self,
        *,
        dim=2048,              # VGGT feature dimension (input and output)
        depth=6,               # number of perceiver layers
        dim_head=64,           # dimension per attention head
        heads=8,               # number of attention heads
        num_latents=64,        # number of compressed output tokens
        ff_mult=4,             # FFN expansion ratio
    ):
        super().__init__()
        self.dim = dim
        self.num_latents = num_latents

        # Learnable latent queries
        self.latents = nn.Parameter(torch.randn(num_latents, dim))

        # Perceiver layers: cross-attention + FFN
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList([
                    PerceiverAttention(dim=dim, dim_head=dim_head, heads=heads),
                    FeedForward(dim=dim, mult=ff_mult),
                ])
            )

        self.norm = nn.LayerNorm(dim)

    def forward(self, x, return_attn: bool = False):
        """
        Args:
            x: VGGT spatial features, shape [B, N, D]
            return_attn: if True, also return last-layer latent→patch attn [B, M, N]
        Returns:
            compressed tokens, shape [B, num_latents, D]
            (optional) attn [B, num_latents, N_patches]
        """
        # VGGT often runs in fp32 while this module may be bf16/fp16.
        x = x.to(dtype=self.latents.dtype, device=self.latents.device)
        b = x.shape[0]

        # Repeat learnable latents for batch
        latents = repeat(self.latents, "n d -> b n d", b=b)

        attn_mn = None
        n_layers = len(self.layers)
        for i, (attn, ff) in enumerate(self.layers):
            if return_attn and i == n_layers - 1:
                delta, attn_mn = attn(x, latents, return_attn=True)
                latents = delta + latents
            else:
                latents = attn(x, latents) + latents
            latents = ff(latents) + latents

        out = self.norm(latents)
        if return_attn:
            return out, attn_mn
        return out


class SpatialPerceiverDecoder(nn.Module):
    """
    Reconstruct VGGT patch tokens from compressed perceiver latents.

    Uses learnable patch queries as Q and compressed latents as KV
    (reuses PerceiverAttention: attn(x=latents, latents=queries)).
    """

    def __init__(
        self,
        *,
        dim=2048,
        depth=4,
        dim_head=64,
        heads=8,
        max_num_patches=2048,
        ff_mult=4,
    ):
        super().__init__()
        self.dim = dim
        self.max_num_patches = int(max_num_patches)
        self.queries = nn.Parameter(torch.randn(self.max_num_patches, dim) * 0.02)

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList([
                    PerceiverAttention(dim=dim, dim_head=dim_head, heads=heads),
                    FeedForward(dim=dim, mult=ff_mult),
                ])
            )
        self.norm = nn.LayerNorm(dim)

    def forward(self, latents: torch.Tensor, num_patches: int) -> torch.Tensor:
        """
        Args:
            latents: [B, M, D] compressed tokens
            num_patches: N, number of VGGT patch tokens to reconstruct
        Returns:
            [B, N, D] reconstructed patch tokens
        """
        if num_patches > self.max_num_patches:
            raise ValueError(
                f"num_patches={num_patches} exceeds max_num_patches={self.max_num_patches}"
            )
        b = latents.shape[0]
        queries = repeat(self.queries[:num_patches], "n d -> b n d", b=b)
        queries = queries.to(dtype=latents.dtype, device=latents.device)

        for attn, ff in self.layers:
            # Q=queries, KV=latents
            queries = attn(latents, queries) + queries
            queries = ff(queries) + queries
        return self.norm(queries)


class SpatialPerceiverVAE(nn.Module):
    """
    Autoencoder / optional beta-VAE around SpatialPerceiverResampler.

    - Encoder (`spatial_perceiver`) is what FastWAMFuture loads as `spatial_perceiver`.
    - Optional stochastic branch: logvar head + reparameterization (KL on latents).
    - Decoder reconstructs frozen VGGT patch tokens.
    """

    def __init__(
        self,
        *,
        dim=2048,
        encoder_depth=6,
        decoder_depth=4,
        dim_head=64,
        heads=8,
        num_latents=64,
        max_num_patches=2048,
        ff_mult=4,
        use_vae: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.num_latents = num_latents
        self.use_vae = bool(use_vae)

        self.encoder = SpatialPerceiverResampler(
            dim=dim,
            depth=encoder_depth,
            dim_head=dim_head,
            heads=heads,
            num_latents=num_latents,
            ff_mult=ff_mult,
        )
        self.to_logvar = nn.Linear(dim, dim, bias=False) if self.use_vae else None
        self.decoder = SpatialPerceiverDecoder(
            dim=dim,
            depth=decoder_depth,
            dim_head=dim_head,
            heads=heads,
            max_num_patches=max_num_patches,
            ff_mult=ff_mult,
        )

    def encode(self, x: torch.Tensor, sample: bool = False):
        """
        Returns:
            z: [B, M, D] (sampled if use_vae and sample=True, else deterministic)
            mu: [B, M, D]
            logvar: [B, M, D] or None
        """
        mu = self.encoder(x)
        if not self.use_vae:
            return mu, mu, None
        logvar = self.to_logvar(mu)
        if sample and self.training:
            std = torch.exp(0.5 * logvar.float()).to(dtype=mu.dtype)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu
        return z, mu, logvar

    def forward(self, x: torch.Tensor, sample: bool = True):
        """
        Args:
            x: VGGT patch tokens [B, N, D]
        Returns:
            dict with recon, mu, logvar, z
        """
        z, mu, logvar = self.encode(x, sample=sample)
        recon = self.decoder(z, num_patches=int(x.shape[1]))
        return {"recon": recon, "mu": mu, "logvar": logvar, "z": z}

    def encoder_state_dict(self):
        """Weights compatible with FastWAM `spatial_perceiver`."""
        return self.encoder.state_dict()

    @staticmethod
    def kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        # mean over batch / tokens / dim
        return -0.5 * torch.mean(1.0 + logvar.float() - mu.float().pow(2) - logvar.float().exp())

    @staticmethod
    def recon_loss(pred: torch.Tensor, target: torch.Tensor, cosine_weight: float = 0.5) -> torch.Tensor:
        mse = torch.nn.functional.mse_loss(pred.float(), target.float())
        pred_n = torch.nn.functional.normalize(pred.float(), dim=-1)
        target_n = torch.nn.functional.normalize(target.float(), dim=-1)
        cosine = (1.0 - (pred_n * target_n).sum(dim=-1)).mean()
        return mse + float(cosine_weight) * cosine
