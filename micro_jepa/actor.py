"""
Module 5: Ground-Truth MPC Actor for Debugging.
Bypasses ALL neural networks to verify cost and selection mechanics.
"""
from __future__ import annotations
import math
import random
from typing import List
import torch

from micro_jepa.environment import Action, Vector2D

class Actor:
    def __init__(
        self,
        encoder,
        world_model,
        cost_module,
        configurator,
        num_candidates: int = 100,  # Increase the candidate count for better search coverage
        horizon: int = 8,           # Look a bit further ahead
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.configurator = configurator
        self.num_candidates = num_candidates
        self.horizon = horizon
        self.device = device
        self.last_action = torch.zeros(2, device=self.device)

    def _sample_action_sequences(self, inertia_weight: float = 0.2) -> torch.Tensor:
        sequences = torch.zeros((self.num_candidates, self.horizon, 2), device=self.device)
        prev_action = self.last_action.repeat(self.num_candidates, 1)
        
        for h in range(self.horizon):
            random_noise = torch.rand((self.num_candidates, 2), device=self.device) * 2.0 - 1.0
            if h == 0:
                current_action = inertia_weight * prev_action + (1 - inertia_weight) * random_noise
            else:
                current_action = inertia_weight * sequences[:, h-1, :] + (1 - inertia_weight) * random_noise
            sequences[:, h, :] = torch.clamp(current_action, -1.0, 1.0)
            
        return sequences

    def plan(
        self,
        raw_state_vector: List[float],
        obstacle_vectors: List[List[float]],
        num_obstacles: int,
    ) -> Action:
        """Purely geometric planning over real coordinates (x, y)."""

        # 1. Current real agent position (the first two elements of the state vector)
        current_x = raw_state_vector[0]
        current_y = raw_state_vector[1]

        # 2. Real goal position from the configurator
        goal_x = self.configurator.goal.target_position.x
        goal_y = self.configurator.goal.target_position.y

        # 3. Sample candidate action sequences
        candidates = self._sample_action_sequences(inertia_weight=0.2)  # [K, H, 2]
        trajectory_cost = torch.zeros(self.num_candidates, device=self.device)

        # Assume a standard step scale of 0.5 (adjust if your environment uses a different value).
        STEP_SCALE = 0.5

        # 4. Deterministic geometric rollout
        for k in range(self.num_candidates):
            pred_x = current_x
            pred_y = current_y
            cost = 0.0
            
            for h in range(self.horizon):
                dx = candidates[k, h, 0].item()
                dy = candidates[k, h, 1].item()
                
                # Apply the real-world kinematics: x_{t+1} = x_t + dx * scale
                pred_x += dx * STEP_SCALE
                pred_y += dy * STEP_SCALE

                # Compute the real squared Euclidean distance to the goal
                dist_to_goal_sq = (pred_x - goal_x) ** 2 + (pred_y - goal_y) ** 2

                # Geometric obstacle penalty
                obstacle_penalty = 0.0
                for obs in obstacle_vectors:
                    # Assume obstacle_vectors contains pairs [obs_x, obs_y]
                    obs_x, obs_y = obs[0], obs[1]
                    dist_to_obs_sq = (pred_x - obs_x) ** 2 + (pred_y - obs_y) ** 2
                    if dist_to_obs_sq < (0.5 ** 2):  # Geometric safety radius
                        obstacle_penalty += 10.0
                
                cost += dist_to_goal_sq + obstacle_penalty
                
            trajectory_cost[k] = cost

        # 5. Select and execute the best trajectory
        best_idx = int(torch.argmin(trajectory_cost).item())
        best_first_action = candidates[best_idx, 0, :]
        
        self.last_action = best_first_action.clone()

        dx = float(best_first_action[0].item())
        dy = float(best_first_action[1].item())

        # Progressive damping near the goal: smoothly slow the action
        # when the agent is within 2 units of the star.
        dist_to_goal = math.hypot(current_x - goal_x, current_y - goal_y)
        if dist_to_goal < 2.0:
            scale = max(0.0, dist_to_goal / 2.0)
            dx *= scale
            dy *= scale

        return Action(dx=dx, dy=dy)