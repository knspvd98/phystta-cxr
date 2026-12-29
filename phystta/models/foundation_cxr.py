"""Spatial-Physics RAD-DINO (MIT): 518x518 patch Attention-MIL + Acquisition-FiLM."""

from __future__ import annotations


import torch
import torch.nn as nn

from phystta.safety.license_guard import assert_commercial_clean

RADDINO_EMBED_DIM = 768  # ViT-B/14 hidden size
CXR_PHYS_DIM = 5


class GatedAttentionMILHead(nn.Module):
    """Per-class Gated Attention-MIL over ViT patch tokens + zero-init Acquisition-FiLM."""

    def __init__(
        self,
        embed_dim: int = RADDINO_EMBED_DIM,
        num_classes: int = 5,
        phys_dim: int = CXR_PHYS_DIM,
        attn_dim: int = 128,
        phys_hidden: int = 32,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.attn_V = nn.Linear(embed_dim, attn_dim)
        self.attn_U = nn.Linear(embed_dim, attn_dim)
        self.attn_W = nn.Linear(attn_dim, num_classes)

        self.phys_norm = nn.LayerNorm(phys_dim)
        self.film = nn.Sequential(
            nn.Linear(phys_dim, phys_hidden),
            nn.GELU(),
            nn.Linear(phys_hidden, embed_dim * 2),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

        self.classifiers = nn.ModuleList(
            [nn.Linear(embed_dim * 2, 1) for _ in range(num_classes)]
        )

    def forward(
        self,
        cls_token: torch.Tensor,
        patch_tokens: torch.Tensor,
        u_phys: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        cls_token: (B, D)
        patch_tokens: (B, P, D) where P = 1369 (37x37) for RAD-DINO 518px
        u_phys: (B, phys_dim)
        """
        # Gated attention weights per class: (B, C, P)
        a_v = torch.tanh(self.attn_V(patch_tokens))
        a_u = torch.sigmoid(self.attn_U(patch_tokens))
        attn_logits = self.attn_W(a_v * a_u).transpose(1, 2)  # (B, C, P)
        attn_weights = torch.softmax(attn_logits, dim=-1)

        # Modulate patch-pooled & cls features with zero-init physics FiLM
        gamma_beta = self.film(self.phys_norm(u_phys))
        d_gamma, beta = gamma_beta.chunk(2, dim=-1)
        cls_mod = (1.0 + d_gamma) * cls_token + beta

        # Class-specific bags: (B, C, D)
        bags = torch.bmm(attn_weights, patch_tokens)
        bags_mod = (1.0 + d_gamma.unsqueeze(1)) * bags + beta.unsqueeze(1)

        logits = []
        for c in range(self.num_classes):
            feat_c = torch.cat([cls_mod, bags_mod[:, c, :]], dim=-1)
            logits.append(self.classifiers[c](feat_c))
        logits_t = torch.cat(logits, dim=-1)
        return {
            "logits": logits_t,
            "attention_maps": attn_weights,
            "cls_fused": cls_mod,
        }


class SpatialPhysicsRADDINO(nn.Module):
    """Wraps microsoft/rad-dino (MIT) with 518px Attention-MIL and Acquisition-FiLM."""

    def __init__(
        self,
        num_classes: int = 5,
        pretrained_name: str = "microsoft/rad-dino",
        commercial: bool = False,
        backbone: nn.Module | None = None,
    ):
        super().__init__()
        assert_commercial_clean(["rad-dino"], commercial=commercial)
        if backbone is None:
            from transformers import AutoModel

            self.backbone = AutoModel.from_pretrained(pretrained_name)
        else:
            self.backbone = backbone
        embed_dim = getattr(
            getattr(self.backbone, "config", None), "hidden_size", RADDINO_EMBED_DIM
        )
        self.head = GatedAttentionMILHead(embed_dim=embed_dim, num_classes=num_classes)

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.head.parameters():
            p.requires_grad = True

    def forward(
        self, pixel_values: torch.Tensor, u_phys: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        out = self.backbone(pixel_values=pixel_values)
        tokens = out.last_hidden_state
        cls_token = tokens[:, 0, :]
        # RAD-DINO (DINOv2) may have register tokens; take trailing 1369 spatial patches or all non-cls if smaller
        n_patches = tokens.shape[1] - 1
        patch_tokens = tokens[:, -1369:, :] if n_patches >= 1369 else tokens[:, 1:, :]
        return self.head(cls_token, patch_tokens, u_phys)
