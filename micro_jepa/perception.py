"""
Module 2: MLP Encoder for JEPA-style latent representations.
Maps a raw state vector into a latent embedding without fixed geometric blocks.
"""
from __future__ import annotations
import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 16, hidden_dim: int = 64) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a state vector into a latent embedding."""
        return self.net(x)