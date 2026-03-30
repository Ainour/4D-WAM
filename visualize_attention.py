"""
Attention Map 可视化工具
用于可视化 transformer 的 self-attention 和 cross-attention
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Optional


def visualize_attention_map(
    attn_weights: torch.Tensor,
    save_path: str,
    title: str = "Attention Map",
    layer_idx: int = 0,
    head_idx: Optional[int] = None,
    max_tokens: int = 100
):
    """
    可视化单个 attention map

    Args:
        attn_weights: attention weights tensor, shape [batch, heads, query_len, key_len]
        save_path: 保存路径
        title: 图像标题
        layer_idx: 层索引（用于文件名）
        head_idx: 指定可视化的头索引，None 则平均所有头
        max_tokens: 最多显示的 token 数量
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 取第一个 batch
    attn = attn_weights[0].cpu()

    if head_idx is not None:
        # 可视化指定的头
        attn = attn[head_idx]
        head_info = f"head_{head_idx}"
    else:
        # 平均所有头
        attn = attn.mean(dim=0)
        head_info = "avg_heads"

    # 截断到最大 token 数
    attn = attn[:max_tokens, :max_tokens]

    # 绘图
    plt.figure(figsize=(12, 10))
    im = plt.imshow(attn.numpy(), cmap='hot', aspect='auto', interpolation='nearest')
    plt.colorbar(im, label='Attention Weight')
    plt.title(f"{title} - {head_info}")
    plt.xlabel('Key Tokens')
    plt.ylabel('Query Tokens')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def visualize_all_attention_maps(
    attention_maps: Dict[str, torch.Tensor],
    save_dir: str,
    max_tokens: int = 100,
    visualize_heads: bool = False
):
    """
    批量可视化所有 attention maps

    Args:
        attention_maps: attention maps 字典
        save_dir: 保存目录
        max_tokens: 最多显示的 token 数量
        visualize_heads: 是否可视化每个单独的头
    """
    os.makedirs(save_dir, exist_ok=True)

    for name, attn_weights in attention_maps.items():
        print(f"Visualizing {name}...")

        # 保存原始 tensor
        torch.save(attn_weights, os.path.join(save_dir, f"{name}.pt"))

        # 可视化平均头
        avg_path = os.path.join(save_dir, f"{name}_avg.png")
        visualize_attention_map(
            attn_weights, avg_path, title=name,
            head_idx=None, max_tokens=max_tokens
        )

        # 如果需要，可视化每个单独的头
        if visualize_heads:
            num_heads = attn_weights.shape[1]
            for head_idx in range(min(num_heads, 8)):  # 最多显示 8 个头
                head_path = os.path.join(save_dir, f"{name}_head{head_idx}.png")
                visualize_attention_map(
                    attn_weights, head_path, title=name,
                    head_idx=head_idx, max_tokens=max_tokens
                )


def visualize_spatial_attention(
    attn_weights: torch.Tensor,
    height: int,
    width: int,
    save_path: str,
    head_idx: int = 0,
    channel: str = 'avg'
):
    """
    将 spatial attention 可视化为热力图
    适用于图像/视频模型的 spatial attention

    Args:
        attn_weights: attention weights, shape [batch, heads, query_len, key_len]
        height: 空间高度
        width: 空间宽度
        save_path: 保存路径
        head_idx: 头索引
        channel: 'avg' 或具体头索引
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    attn = attn_weights[0].cpu()

    if channel == 'avg':
        attn = attn.mean(dim=0)
    else:
        attn = attn[channel]

    # 假设 spatial tokens 的排列是先展平再组合
    # 这可能需要根据你的具体 token 排列方式调整
    spatial_attn = attn[:height*width, :height*width]

    # 重新 reshape 为 2D
    try:
        spatial_attn = spatial_attn.reshape(height, width, height, width)

        # 计算 query 每个位置对所有 key 位置的平均 attention
        avg_spatial_attn = spatial_attn.mean(dim=2)  # [height, width]

        plt.figure(figsize=(8, 8))
        plt.imshow(avg_spatial_attn.numpy(), cmap='hot', interpolation='nearest')
        plt.colorbar(label='Attention')
        plt.title(f'Spatial Attention (Head {head_idx})')
        plt.axis('off')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    except:
        print(f"Failed to reshape spatial attention for shape {attn.shape}")


def extract_attention_from_model(model):
    """
    从模型中提取所有已保存的 attention maps

    Returns:
        Dict[str, torch.Tensor]: attention maps 字典
    """
    attention_maps = {}

    for block_idx, block in enumerate(model.transformer_blocks):
        # self-attention
        if hasattr(block.attn1, 'saved_attention_weights'):
            attn1_weights = block.attn1.saved_attention_weights.get('attn_weights')
            if attn1_weights is not None:
                attention_maps[f'block_{block_idx:02d}_self_attn'] = attn1_weights

        # cross-attention
        if hasattr(block.attn2, 'saved_attention_weights'):
            attn2_weights = block.attn2.saved_attention_weights.get('attn_weights')
            if attn2_weights is not None:
                attention_maps[f'block_{block_idx:02d}_cross_attn'] = attn2_weights

    # action blocks (如果存在)
    if hasattr(model, 'action_blocks'):
        for block_idx, block in enumerate(model.action_blocks):
            if hasattr(block.attn, 'saved_attention_weights'):
                attn_weights = block.attn.saved_attention_weights.get('attn_weights')
                if attn_weights is not None:
                    attention_maps[f'action_block_{block_idx:02d}_attn'] = attn_weights

    return attention_maps


def quick_visualize(model, save_dir="attention_vis", max_tokens=100, spatial_size=None):
    """
    快速可视化模型的所有 attention maps

    Args:
        model: transformer 模型
        save_dir: 保存目录
        max_tokens: 最大显示 token 数
        spatial_size: (height, width) 元组，用于 spatial attention 可视化
    """
    attention_maps = extract_attention_from_model(model)

    print(f"Found {len(attention_maps)} attention maps")

    # 标准可视化
    visualize_all_attention_maps(attention_maps, save_dir, max_tokens=max_tokens)

    # spatial 可视化（如果提供尺寸）
    if spatial_size is not None:
        height, width = spatial_size
        spatial_dir = os.path.join(save_dir, "spatial")
        for name, attn_weights in attention_maps.items():
            visualize_spatial_attention(
                attn_weights, height, width,
                os.path.join(spatial_dir, f"{name}_spatial.png")
            )

    print(f"Attention maps saved to {save_dir}")
    return attention_maps
