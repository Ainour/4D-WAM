"""GEMM cost of putting spatial tokens in attention versus preserve-mass.

Direct spatial keeps one joint attention and lets action read spatial keys
inside that softmax. Preserve-mass runs that same attention, then recomputes
the action-query scores and replaces only the spatial-current value mix.
The second score GEMM is the extra cost. A multiply-add counts as 2 FLOPs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AttentionLayout:
    """Token counts for one MoT attention call."""

    name: str
    queries: int
    video_keys: int
    spatial_current_keys: int
    spatial_future_keys: int
    action_keys: int
    action_queries: int

    @property
    def keys(self) -> int:
        return (
            self.video_keys
            + self.spatial_current_keys
            + self.spatial_future_keys
            + self.action_keys
        )

    @property
    def keys_without_spatial(self) -> int:
        return self.video_keys + self.action_keys


@dataclass(frozen=True)
class GemmCost:
    """Matmul FLOPs for one attention layer. Softmax is counted separately."""

    qk_flops: int
    av_flops: int
    softmax_elements: int

    @property
    def gemm_flops(self) -> int:
        return self.qk_flops + self.av_flops


def gemm_flops(batch: int, heads: int, queries: int, keys: int, dim: int) -> int:
    """FLOPs of one ``[B,H,Q,D] x [B,H,K,D]`` GEMM."""
    return 2 * int(batch) * int(heads) * int(queries) * int(keys) * int(dim)


def attention_gemm_cost(
    batch: int,
    heads: int,
    queries: int,
    keys: int,
    dim: int,
) -> GemmCost:
    """QK plus AV for one dense attention, including masked keys still in K."""
    one = gemm_flops(batch, heads, queries, keys, dim)
    return GemmCost(
        qk_flops=one,
        av_flops=one,
        softmax_elements=int(batch) * int(heads) * int(queries) * int(keys),
    )


def direct_spatial_cost(
    layout: AttentionLayout,
    *,
    batch: int,
    heads: int,
    dim: int,
) -> GemmCost:
    """One attention whose key sequence already contains the spatial tokens."""
    return attention_gemm_cost(batch, heads, layout.queries, layout.keys, dim)


def spatial_key_marginal_cost(
    layout: AttentionLayout,
    *,
    batch: int,
    heads: int,
    dim: int,
) -> GemmCost:
    """Extra QK and AV caused by appending spatial keys to the same queries.

    This is the dense upper bound. A kernel that skips masked spatial-future
    keys does less work; the concatenated sequence used by infer still carries
    those future tokens.
    """
    spatial_keys = layout.spatial_current_keys + layout.spatial_future_keys
    full = attention_gemm_cost(batch, heads, layout.queries, layout.keys, dim)
    without = attention_gemm_cost(
        batch, heads, layout.queries, layout.keys_without_spatial, dim
    )
    return GemmCost(
        qk_flops=full.qk_flops - without.qk_flops,
        av_flops=full.av_flops - without.av_flops,
        softmax_elements=int(batch) * int(heads) * int(layout.queries) * spatial_keys,
    )


def preserve_mass_extra_cost(
    layout: AttentionLayout,
    *,
    batch: int,
    heads: int,
    dim: int,
) -> GemmCost:
    """Second action-query QK over all keys, plus the spatial-current correction AV.

    Matches ``MoTActionSpatialMiddleCopy``: native attention is unchanged, then
    ``_joint_attention`` recomputes action scores and one einsum mixes spatial
    values with the mass-preserving weight delta.
    """
    qk = gemm_flops(batch, heads, layout.action_queries, layout.keys, dim)
    av = gemm_flops(
        batch, heads, layout.action_queries, layout.spatial_current_keys, dim
    )
    return GemmCost(
        qk_flops=qk,
        av_flops=av,
        softmax_elements=(
            int(batch) * int(heads) * int(layout.action_queries) * int(layout.keys)
        ),
    )


def robotwin_mix5_layouts(
    *,
    spatial_tokens: int = 80,
    video_tokens_per_frame: int = 120,
    latent_frames: int = 9,
    action_tokens: int = 32,
) -> dict[str, AttentionLayout]:
    """RoboTwin mix5 lengths used by grid preserve-mass.

    Training video is ``latent_frames`` of ``12 x 10`` tokens. Infer encodes
    only the first frame, but still concatenates a spatial-future placeholder
    of the same length as spatial-current. Action queries are the 32-step chunk.
    """
    if spatial_tokens <= 0 or action_tokens <= 0 or latent_frames <= 0:
        raise ValueError("Token counts must be positive.")
    train_video = latent_frames * video_tokens_per_frame
    train_queries = train_video + 2 * spatial_tokens + action_tokens
    infer_video = video_tokens_per_frame
    infer_keys_prefix = infer_video + 2 * spatial_tokens
    return {
        "train_joint": AttentionLayout(
            name="train_joint",
            queries=train_queries,
            video_keys=train_video,
            spatial_current_keys=spatial_tokens,
            spatial_future_keys=spatial_tokens,
            action_keys=action_tokens,
            action_queries=action_tokens,
        ),
        "infer_prefill": AttentionLayout(
            name="infer_prefill",
            queries=infer_keys_prefix,
            video_keys=infer_video,
            spatial_current_keys=spatial_tokens,
            spatial_future_keys=spatial_tokens,
            action_keys=0,
            action_queries=0,
        ),
        "infer_action": AttentionLayout(
            name="infer_action",
            queries=action_tokens,
            video_keys=infer_video,
            spatial_current_keys=spatial_tokens,
            spatial_future_keys=spatial_tokens,
            action_keys=action_tokens,
            action_queries=action_tokens,
        ),
    }


def scale_cost(cost: GemmCost, repeats: int) -> GemmCost:
    repeats = int(repeats)
    return GemmCost(
        qk_flops=cost.qk_flops * repeats,
        av_flops=cost.av_flops * repeats,
        softmax_elements=cost.softmax_elements * repeats,
    )


def add_cost(left: GemmCost, right: GemmCost) -> GemmCost:
    return GemmCost(
        qk_flops=left.qk_flops + right.qk_flops,
        av_flops=left.av_flops + right.av_flops,
        softmax_elements=left.softmax_elements + right.softmax_elements,
    )


def one_inference_cost(
    *,
    batch: int = 1,
    heads: int = 24,
    dim: int = 128,
    layers: int = 30,
    denoise_steps: int = 10,
    spatial_tokens: int = 80,
    preserve_layers: int = 30,
) -> dict[str, GemmCost]:
    """GEMM cost of one action-only infer: one prefill plus every denoise step.

    Prefill is shared. Preserve-mass adds the action-query score GEMM and the
    spatial-current correction on each active layer of each denoise step.
    """
    layouts = robotwin_mix5_layouts(spatial_tokens=spatial_tokens)
    prefill = scale_cost(
        direct_spatial_cost(layouts["infer_prefill"], batch=batch, heads=heads, dim=dim),
        layers,
    )
    action = scale_cost(
        direct_spatial_cost(layouts["infer_action"], batch=batch, heads=heads, dim=dim),
        layers * denoise_steps,
    )
    extra = scale_cost(
        preserve_mass_extra_cost(layouts["infer_action"], batch=batch, heads=heads, dim=dim),
        preserve_layers * denoise_steps,
    )
    direct = add_cost(prefill, action)
    return {"direct": direct, "extra": extra, "preserve": add_cost(direct, extra)}
