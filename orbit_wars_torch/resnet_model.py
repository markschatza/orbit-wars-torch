"""Tabular ResNet checkpoint support for the current Orbit Wars model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TabularResNet(nn.Module):
    def __init__(self, input_dim: int, width: int = 256, depth: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(input_dim, width),
            nn.SiLU(),
        ]
        for _ in range(depth):
            layers.append(ResidualBlock(width, dropout))
        layers.extend(
            [
                nn.LayerNorm(width),
                nn.Linear(width, width // 2),
                nn.SiLU(),
                nn.Linear(width // 2, 1),
            ]
        )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TabularResNetPredictor:
    """Small inference wrapper for current `.pt` checkpoints."""

    def __init__(
        self,
        model: TabularResNet,
        feature_mean: torch.Tensor,
        feature_std: torch.Tensor,
        *,
        target: str,
    ) -> None:
        self.model = model
        self.feature_mean = feature_mean
        self.feature_std = feature_std
        self.target = target

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @torch.no_grad()
    def predict_tensor(self, features: torch.Tensor) -> torch.Tensor:
        features = features.to(self.device, dtype=torch.float32)
        input_dim = int(self.feature_mean.numel())
        if features.shape[1] > input_dim:
            features = features[:, :input_dim]
        elif features.shape[1] < input_dim:
            pad = torch.zeros(
                (features.shape[0], input_dim - features.shape[1]),
                dtype=features.dtype,
                device=features.device,
            )
            features = torch.cat([features, pad], dim=1)
        normalized = (features - self.feature_mean) / self.feature_std
        return self.model(normalized)


def load_tabular_resnet_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> TabularResNetPredictor:
    checkpoint_path = Path(path)
    checkpoint: dict[str, Any] = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["model_config"]
    model = TabularResNet(
        input_dim=int(config["input_dim"]),
        width=int(config["width"]),
        depth=int(config["depth"]),
        dropout=float(config["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    feature_mean = torch.as_tensor(checkpoint["feature_mean"], dtype=torch.float32, device=device)
    feature_std = torch.as_tensor(checkpoint["feature_std"], dtype=torch.float32, device=device)
    target = checkpoint.get("target", "immediate_delta")
    return TabularResNetPredictor(model, feature_mean, feature_std, target=target)


__all__ = [
    "ResidualBlock",
    "TabularResNet",
    "TabularResNetPredictor",
    "load_tabular_resnet_checkpoint",
]
