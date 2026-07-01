"""
Module 4: Cost / Energy Function.

In LeCun's papers this is often called the "Energy-Based Model" (EBM)
component: a scalar E(z_pred, z_goal, ...) measuring how undesirable a
predicted latent state is. The Actor (Module 5) will search for action
sequences that minimize this energy.

All computation happens in LATENT space — never by decoding predicted
latents back into (x, y) coordinates. This is the crucial JEPA
constraint: the agent judges "is this good or bad" using the same
abstract representation it reasons in, avoiding a symmetry-breaking
round-trip through raw coordinate space.
"""
from __future__ import annotations
import torch


class CostModule:
    """
    Computes a scalar cost for a batch of predicted latent states.

    cost = goal_weight * ||z_pred - z_goal||^2
         + obstacle_weight * sum_i max(0, safety_radius - dist_i)^2

    The obstacle term is a latent-space proxy for a hinge/barrier
    penalty: because our latent space is trained to preserve enough
    structure to predict transitions, Euclidean distance in latent
    space correlates with physical proximity — good enough for this
    educational-scale environment. See README limitations section.
    """

    def __init__(self, goal_weight: float, obstacle_weight: float, safety_radius: float) -> None:
        self.goal_weight: float = goal_weight
        self.obstacle_weight: float = obstacle_weight
        self.safety_radius: float = safety_radius

def compute(
        self,
        z_pred: torch.Tensor,
        z_goal: torch.Tensor,
        z_obstacles: torch.Tensor,
    ) -> torch.Tensor:
        # --- Goal term: pull toward the goal's latent embedding ---
        goal_diff: torch.Tensor = z_pred - z_goal
        goal_cost: torch.Tensor = self.goal_weight * (goal_diff ** 2).sum(dim=-1)

        # If there are no obstacles, return the goal cost directly to avoid empty-tensor work.
        if z_obstacles.shape[0] == 0:
            return goal_cost

        # --- Obstacle term: push away (quadratic MSE, consistent with the goal term) ---
        diffs: torch.Tensor = z_pred.unsqueeze(1) - z_obstacles.unsqueeze(0)  # [N, M, D]
        sq_dists: torch.Tensor = (diffs ** 2).sum(dim=-1)  # [N, M]

        safety_sq = self.safety_radius ** 2

        # Penalize only when the squared distance is smaller than the safety radius squared.
        obstacle_cost = self.obstacle_weight * torch.clamp(safety_sq - sq_dists, min=0.0).sum(dim=-1)

        return goal_cost + obstacle_cost