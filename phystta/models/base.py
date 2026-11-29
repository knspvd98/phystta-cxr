from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelOutput:
    logits: torch.Tensor
    probs: torch.Tensor
    uncertainty: Optional[torch.Tensor] = None
    aleatoric: Optional[torch.Tensor] = None
    epistemic: Optional[torch.Tensor] = None
    features: Optional[torch.Tensor] = None


class BaseModel(nn.Module):
    def __init__(self, num_classes: int, in_chans: int = 1):
        super().__init__()
        self.num_classes = num_classes
        self.in_chans = in_chans

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.forward_features(x)
        logits = self.forward(x)
        return logits, features

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        return torch.sigmoid(logits)

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        return (self.predict_proba(x) >= threshold).float()

    def enable_dropout(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d,
                                   nn.AlphaDropout, nn.FeatureAlphaDropout)) and module.p > 0:
                module.train()

    @torch.no_grad()
    def mc_dropout_predict(self, x: torch.Tensor, passes: int = 20) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return mean probability and predictive entropy across dropout passes."""
        if passes < 2:
            raise ValueError("MC dropout requires at least two inference passes")
        flags = [(module, module.training) for module in self.modules()]
        self.eval()
        self.enable_dropout()
        try:
            if not any(module.training for module, _ in flags):
                raise ValueError("MC dropout requires an active dropout layer")
            mean = torch.stack([self.predict_proba(x) for _ in range(passes)]).mean(dim=0)
            entropy = -(torch.special.xlogy(mean, mean) + torch.special.xlogy(1 - mean, 1 - mean))
            return mean, entropy
        finally:
            for module, training in flags:
                module.training = training
