"""
Module 3: World Model (The Predictor) — the heart of JEPA.

Implements Pred(z_t, a_t) -> ẑ_{t+1}.

This is what distinguishes JEPA from a generative/autoregressive model:
the predictor NEVER predicts in raw input space (no pixel/coordinate
regression, no token generation). It predicts the *next latent
embedding* of the world. This means it can express "I don't know exactly
what happens, but here's a plausible abstract outcome" without being
forced to hallucinate fine-grained, often-irrelevant detail — the
central architectural fix for the LLM "hallucination" failure mode
described in the README.

The World Model is trained jointly with the Encoder via a single loss:
    L = || Pred(Enc(x_t), a_t) - Enc(x_{t+1}) ||^2
Note Enc(x_{t+1}) is detached (stop-gradient) — this is the standard
JEPA trick to prevent the trivial collapse where both sides of the loss
shrink to a constant to trivially minimize distance.
"""
from __future__ import annotations
import torch
import torch.nn as nn


class WorldModel(nn.Module):
    """
    MLP predictor: concat(z_t, a_t) -> ẑ_{t+1}.

    Given how simple the underlying environment dynamics are (linear
    agent motion + sinusoidal obstacle motion), a shallow MLP is
    expressive enough to model one-step-ahead latent transitions
    reliably within the training budget in train.py.
    """

    def __init__(self, latent_dim: int, action_dim: int = 2, hidden_dim: int = 64) -> None:
        super().__init__()
        self.latent_dim: int = latent_dim
        self.action_dim: int = action_dim
        self.net: nn.Sequential = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_t: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        """
        z_t: [batch, latent_dim]  current latent state
        a_t: [batch, action_dim]  candidate action
        returns ẑ_{t+1}: [batch, latent_dim]  predicted NEXT latent state
        """
        x = torch.cat([z_t, a_t], dim=-1)
        # Residual update: preserve directional consistency by predicting a delta on top of z_t.
        return z_t + self.net(x)