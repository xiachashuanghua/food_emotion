"""Joint valence/arousal regression from two pooled image embeddings.

Use My_model(pretrained=True) for generic timm initialization. A matching MAE
encoder checkpoint can be supplied through mae_checkpoint. For a saved full
training run, construct My_model() and strictly load its model_state.
Outputs have shape (batch, 2), ordered as valence, arousal.
"""


from __future__ import annotations

from typing import Optional

import timm
import torch
from torch import nn


def _flatten_features(x: torch.Tensor | tuple | list) -> torch.Tensor:
    if isinstance(x, (tuple, list)):
        x = x[-1]
    if x.ndim == 4:
        return x.mean(dim=(2, 3))
    if x.ndim == 3:
        return x[:, 0]
    return x


class RegressionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2, hidden_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimpleExpert(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        self.layernorm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layernorm(x + self.net(x))


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attn_ab = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.attn_ba = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_a = nn.LayerNorm(dim)
        self.norm_b = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a_seq = a.unsqueeze(1)
        b_seq = b.unsqueeze(1)
        attn_ab, _ = self.attn_ab(a_seq, b_seq, b_seq)
        attn_ba, _ = self.attn_ba(b_seq, a_seq, a_seq)
        a = self.norm_a(a + self.dropout(attn_ab.squeeze(1)))
        b = self.norm_b(b + self.dropout(attn_ba.squeeze(1)))
        return a, b


class GatedResidualFusion(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, prev: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        gate = self.gate(torch.cat([prev, current], dim=1))
        return self.norm(gate * current + (1.0 - gate) * prev)


class EnhancedFusionModule(nn.Module):
    def __init__(
        self,
        mae_feature_dim: int,
        clip_feature_dim: int,
        fused_dim: int,
        out_dim: Optional[int] = None,
        expert_hidden: int = 128,
        num_cross_attn_heads: int = 4,
        num_interaction_blocks: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.fused_dim = fused_dim
        self.out_dim = out_dim or fused_dim
        self.mae_proj = nn.Sequential(
            nn.Linear(mae_feature_dim, fused_dim),
            nn.GELU(),
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
        )
        self.clip_proj = nn.Sequential(
            nn.Linear(clip_feature_dim, fused_dim),
            nn.GELU(),
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
        )
        self.mae_expert_local = SimpleExpert(fused_dim, expert_hidden)
        self.mae_expert_global = SimpleExpert(fused_dim, expert_hidden)
        self.clip_expert_local = SimpleExpert(fused_dim, expert_hidden)
        self.clip_expert_global = SimpleExpert(fused_dim, expert_hidden)
        self.channel_gate = nn.Sequential(
            nn.Linear(fused_dim * 4, fused_dim * 2),
            nn.GELU(),
            nn.Linear(fused_dim * 2, fused_dim * 2),
            nn.Sigmoid(),
        )
        self.cross_attention_blocks = nn.ModuleList(
            [CrossAttentionBlock(fused_dim, num_cross_attn_heads, dropout) for _ in range(num_interaction_blocks)]
        )
        self.cross_layer_fusions = nn.ModuleList(
            [GatedResidualFusion(fused_dim) for _ in range(num_interaction_blocks)]
        )
        self.final_mlp = nn.Sequential(
            nn.Linear(fused_dim * 2, fused_dim),
            nn.GELU(),
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
        )
        self.output_proj = nn.Linear(fused_dim, self.out_dim)

    def forward(self, feature_mae: torch.Tensor, feature_clip: torch.Tensor) -> torch.Tensor:
        mae = self.mae_proj(feature_mae)
        clip = self.clip_proj(feature_clip)
        prev_mae, prev_clip = mae, clip

        for attn_block, residual_fusion in zip(self.cross_attention_blocks, self.cross_layer_fusions):
            mae_attn, clip_attn = attn_block(prev_mae, prev_clip)
            prev_mae = residual_fusion(prev_mae, mae_attn)
            prev_clip = residual_fusion(prev_clip, clip_attn)

        mae_local = self.mae_expert_local(prev_mae)
        mae_global = self.mae_expert_global(prev_mae)
        clip_local = self.clip_expert_local(prev_clip)
        clip_global = self.clip_expert_global(prev_clip)

        gate = self.channel_gate(torch.cat([mae_local, mae_global, clip_local, clip_global], dim=1))
        gate_mae = gate[:, : self.fused_dim]
        gate_clip = gate[:, self.fused_dim :]
        mae_combined = gate_mae * (mae_local + mae_global)
        clip_combined = gate_clip * (clip_local + clip_global)
        fused = self.final_mlp(torch.cat([mae_combined, clip_combined], dim=1))
        return self.output_proj(fused)


class SPMoEFAC(nn.Module):
    def __init__(
        self,
        out_dim: int = 2,
        pretrained: bool = False,
        mae_model: str = "vit_base_patch16_224.mae",
        clip_model: str = "vit_base_patch16_clip_224.openai",
        mae_checkpoint: Optional[str] = None,
        clip_checkpoint: Optional[str] = None,
        fused_dim: int = 1536,
        fusion_out_dim: int = 512,
        head_hidden_dim: int = 512,
        dropout: float = 0.1,
        freeze_backbones: bool = True,
        num_cross_attn_heads: int = 4,
        num_interaction_blocks: int = 2,
    ):
        super().__init__()
        self.mae = timm.create_model(
            mae_model, pretrained=pretrained, num_classes=0, checkpoint_path=mae_checkpoint or ""
        )
        self.clip = timm.create_model(
            clip_model, pretrained=pretrained, num_classes=0, checkpoint_path=clip_checkpoint or ""
        )
        mae_dim = getattr(self.mae, "num_features", None)
        clip_dim = getattr(self.clip, "num_features", None)
        if mae_dim is None or clip_dim is None:
            raise ValueError("Cannot infer MAE/CLIP feature dimensions from timm backbones.")
        self.fusion = EnhancedFusionModule(
            mae_feature_dim=mae_dim,
            clip_feature_dim=clip_dim,
            fused_dim=fused_dim,
            out_dim=fusion_out_dim,
            dropout=dropout,
            num_cross_attn_heads=num_cross_attn_heads,
            num_interaction_blocks=num_interaction_blocks,
        )
        self.head = RegressionHead(fusion_out_dim, out_dim, head_hidden_dim, dropout)
        if freeze_backbones:
            for backbone in (self.mae, self.clip):
                for param in backbone.parameters():
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mae_feat = _flatten_features(self.mae(x))
        clip_feat = _flatten_features(self.clip(x))
        return self.head(self.fusion(mae_feat, clip_feat))


# Preserve the original public constructor name.
My_model = SPMoEFAC


if __name__ == "__main__":
    model = My_model(pretrained=False).eval()
    with torch.inference_mode():
        prediction = model(torch.zeros(1, 3, 224, 224))
    assert prediction.shape == (1, 2) and torch.isfinite(prediction).all()
