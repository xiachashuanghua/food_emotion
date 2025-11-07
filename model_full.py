import torch
import torch.nn as nn
import torch.nn.functional as F

import timm


class SimpleExpert(nn.Module):
    """一个轻量专家：可用于局部/全局分支"""
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )
        self.layernorm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.layernorm(x + self.net(x))  # residual inside expert


class CrossAttentionBlock(nn.Module):
    """双向交叉注意力：A->B 和 B->A"""
    def __init__(self, dim, num_heads, dropout=0.1):
        super().__init__()
        self.attn_AB = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads,
                                             dropout=dropout, batch_first=True)
        self.attn_BA = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads,
                                             dropout=dropout, batch_first=True)
        self.normA = nn.LayerNorm(dim)
        self.normB = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, A, B):
        # A, B: (B, D)
        A_seq = A.unsqueeze(1)  # (B,1,D)
        B_seq = B.unsqueeze(1)
        # A queries B
        attn_AB_out, _ = self.attn_AB(A_seq, B_seq, B_seq)
        # B queries A
        attn_BA_out, _ = self.attn_BA(B_seq, A_seq, A_seq)
        attn_AB_out = attn_AB_out.squeeze(1)  # (B,D)
        attn_BA_out = attn_BA_out.squeeze(1)
        A_updated = self.normA(A + self.dropout(attn_AB_out))
        B_updated = self.normB(B + self.dropout(attn_BA_out))
        return A_updated, B_updated


class GatedResidualFusion(nn.Module):
    """跨层门控残差融合：融合以前的和当前的表示"""
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, prev, current):
        # prev, current: (B, D)
        gate_weight = self.gate(torch.cat([prev, current], dim=1))  # (B, D)
        fused = gate_weight * current + (1 - gate_weight) * prev
        return self.norm(fused)


class EnhancedFusionModule(nn.Module):
    """
    改进版融合模块：融合 MAE 和 CLIP 向量特征（(B, dim)），输出适用于分类头的表示。
    关键组件：
      * Independent projection + expert branches (local/global)
      * 通道级 gate（细粒度通道重标定）
      * 双向交叉注意力互引导
      * 混合专家 (Mixture-of-Experts) 每个模态两个专家
      * 跨层门控残差融合
    输出是 (B, out_dim)，可接 MLP 分类头。
    """
    def __init__(self,
                 mae_feature_dim,
                 clip_feature_dim,
                 fused_dim,
                 out_dim=None,
                 expert_hidden=128,
                 num_cross_attn_heads=4,
                 num_interaction_blocks=2,
                 dropout=0.1):
        super().__init__()
        self.fused_dim = fused_dim
        self.out_dim = out_dim or fused_dim

        # 1. 独立投影
        self.mae_proj = nn.Sequential(
            nn.Linear(mae_feature_dim, fused_dim),
            nn.GELU(),
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout)
        )
        self.clip_proj = nn.Sequential(
            nn.Linear(clip_feature_dim, fused_dim),
            nn.GELU(),
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout)
        )

        # 2. 模态内部的混合专家（local/global 两个专家）
        # MAE 专家
        self.mae_expert_local = SimpleExpert(fused_dim, expert_hidden)
        self.mae_expert_global = SimpleExpert(fused_dim, expert_hidden)
        # CLIP 专家
        self.clip_expert_local = SimpleExpert(fused_dim, expert_hidden)
        self.clip_expert_global = SimpleExpert(fused_dim, expert_hidden)

        # 3. 通道级门控：基于拼接的所有专家输出生成细粒度 gate
        self.channel_gate = nn.Sequential(
            nn.Linear(fused_dim * 4, fused_dim * 2),  # (mae_loc, mae_glob, clip_loc, clip_glob)
            nn.GELU(),
            nn.Linear(fused_dim * 2, fused_dim * 2),
            nn.Sigmoid()
        )  # 输出两个通道级 gate 各自 size fused_dim

        # 4. 多轮交叉注意力交互 + 跨层残差门控
        self.cross_attention_blocks = nn.ModuleList([
            CrossAttentionBlock(fused_dim, num_cross_attn_heads, dropout=dropout)
            for _ in range(num_interaction_blocks)
        ])
        self.cross_layer_fusions = nn.ModuleList([
            GatedResidualFusion(fused_dim) for _ in range(num_interaction_blocks)
        ])

        # 5. 最终融合变换
        self.final_mlp = nn.Sequential(
            nn.Linear(fused_dim * 2, fused_dim),
            nn.GELU(),
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout)
        )
        self.output_proj = nn.Linear(fused_dim, self.out_dim)

    def forward(self, feature_mae, feature_clip):
        """
        输入:
            feature_mae: (B, mae_feature_dim)
            feature_clip: (B, clip_feature_dim)
        输出:
            fused_output: (B, out_dim)
        """
        # 1. 投影
        mae = self.mae_proj(feature_mae)    # (B, D)
        clip = self.clip_proj(feature_clip)  # (B, D)

        # 保存上一层用于跨层残差融合
        prev_mae, prev_clip = mae, clip

        # 2. 多轮交叉注意力 + 跨层门控融合
        for i, attn_block in enumerate(self.cross_attention_blocks):
            mae_attn, clip_attn = attn_block(prev_mae, prev_clip)  # 双向交叉注意力
            # 跨层残差门控融合：上一轮和本轮融合
            fused_mae = self.cross_layer_fusions[i](prev_mae, mae_attn)
            fused_clip = self.cross_layer_fusions[i](prev_clip, clip_attn)
            prev_mae, prev_clip = fused_mae, fused_clip  # 迭代更新

        # 3. 混合专家（local + global）在最终交互后的模态上
        mae_local = self.mae_expert_local(prev_mae)
        mae_global = self.mae_expert_global(prev_mae)
        clip_local = self.clip_expert_local(prev_clip)
        clip_global = self.clip_expert_global(prev_clip)

        # 4. 通道级门控融合：对四个专家输出先拼接，再生成对 MAE/CLIP 的 gate
        expert_cat = torch.cat([mae_local, mae_global, clip_local, clip_global], dim=1)  # (B, 4D)
        gate_vec = self.channel_gate(expert_cat)  # (B, 2D) after sigmoid in gate
        gate_mae = gate_vec[:, :self.fused_dim]   # (B, D)
        gate_clip = gate_vec[:, self.fused_dim:]  # (B, D)

        # 聚合模态（加权 sum of their experts）
        mae_combined = gate_mae * (mae_local + mae_global)  # (B, D)
        clip_combined = gate_clip * (clip_local + clip_global)  # (B, D)

        # 5. 拼接 + 最终融合 MLP
        fused = torch.cat([mae_combined, clip_combined], dim=1)  # (B, 2D)
        fused = self.final_mlp(fused)  # (B, D)
        fused_output = self.output_proj(fused)  # (B, out_dim)

        return fused_output  # 可直接接 MLP 分类头

class My_model(nn.Module):
    def __init__(self):
        super(My_model, self).__init__()
        self.mae=timm.create_model("hf_hub:timm/vit_base_patch16_224.mae", pretrained=False)
        self.clip=timm.create_model("hf_hub:timm/vit_base_patch16_clip_224.openai", pretrained=False)
        self.cagr_block = EnhancedFusionModule(mae_feature_dim=768,
                 clip_feature_dim=512,
                 fused_dim=768*2,
                 out_dim=512,)
        self.final_mlp = nn.Linear(512, 1)
    def forward(self,input_tensor):
        mae_output = self.mae(input_tensor)
        clip_output = self.clip(input_tensor)
        out_pred = self.cagr_block(mae_output, clip_output)
        out_pred = self.final_mlp(out_pred)
        return out_pred
input_tensor = torch.randn(1, 3, 224, 224)
model = My_model()
out_pred = model(input_tensor)
from monai.networks.nets import UNETR