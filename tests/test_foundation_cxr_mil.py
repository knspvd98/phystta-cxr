from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from phystta.models.foundation_cxr import (
    CXR_PHYS_DIM,
    RADDINO_EMBED_DIM,
    SpatialPhysicsRADDINO,
)


class _MockRADDINOBackbone(nn.Module):
    def __init__(self, hidden_size: int = RADDINO_EMBED_DIM):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.proj = nn.Linear(3, hidden_size)

    def forward(self, pixel_values: torch.Tensor):
        b = pixel_values.shape[0]
        # Produce CLS + 1369 spatial tokens
        cls_tok = torch.zeros(
            (b, 1, self.config.hidden_size), device=pixel_values.device
        )
        patches = torch.randn(
            (b, 1369, self.config.hidden_size), device=pixel_values.device
        )
        return SimpleNamespace(last_hidden_state=torch.cat([cls_tok, patches], dim=1))


def test_spatial_physics_raddino_attention_mil_shapes_and_freeze():
    model = SpatialPhysicsRADDINO(
        num_classes=5, commercial=False, backbone=_MockRADDINOBackbone()
    )
    model.freeze_backbone()
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.head.parameters())

    pixels = torch.randn(2, 3, 518, 518)
    u_phys = torch.randn(2, CXR_PHYS_DIM)
    out = model(pixels, u_phys)
    assert out["logits"].shape == (2, 5)
    assert out["attention_maps"].shape == (2, 5, 1369)
    # Attention weights per class must sum to 1 over the 37x37 spatial grid
    assert torch.allclose(
        out["attention_maps"].sum(dim=-1), torch.ones(2, 5), atol=1e-5
    )


def test_per_class_attention_is_not_invariant_to_channel_permutation():
    from phystta.models.foundation_cxr import GatedAttentionMILHead

    torch.manual_seed(7)
    head = GatedAttentionMILHead(embed_dim=768, num_classes=5, phys_dim=CXR_PHYS_DIM)
    head.eval()
    cls_tok = torch.randn(2, 768)
    patches = torch.randn(2, 49, 768)
    u_phys = torch.randn(2, CXR_PHYS_DIM)
    with torch.no_grad():
        out1 = head(cls_tok, patches, u_phys)["logits"]
        # Permute attention output channels (would leave a .mean(dim=1) head invariant!)
        head.attn_W.weight.data = head.attn_W.weight.data.flip(0)
        head.attn_W.bias.data = head.attn_W.bias.data.flip(0)
        out2 = head(cls_tok, patches, u_phys)["logits"]
    assert float((out1 - out2).abs().max()) > 1e-2
