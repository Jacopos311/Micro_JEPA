"""
Module 1: Configurator.

In LeCun's architecture, the Configurator is responsible for translating
a high-level, abstract task ("go to the kitchen") into a concrete
objective the rest of the system can optimize — typically a target
representation in latent space and a set of cost weights.

Here the "task" is simply a target (x, y) coordinate. The Configurator's
job is to hold that goal as a strict, validated data structure and (once
an encoder exists) project it into the same latent space the World Model
reasons in, so cost comparisons are apples-to-apples (z_goal vs z_pred),
never raw pixels/coordinates vs latents.
"""
from __future__ import annotations
from typing import List, Optional
import torch
from pydantic import BaseModel, Field

from micro_jepa.environment import Vector2D, RawState


class Goal(BaseModel):
    """Strictly-typed task specification. This is intentionally the ONLY
    thing a human (or higher-level planner) needs to supply — everything
    downstream (latent goal, cost weights) is derived from it."""
    target_position: Vector2D
    obstacle_safety_radius: float = Field(default=1.0, gt=0.0)
    goal_weight: float = Field(default=1.0, description="Weight on reaching target")
    obstacle_weight: float = Field(default=5.0, description="Weight on obstacle avoidance")

    class Config:
        arbitrary_types_allowed = True


class Configurator:
    """
    Owns the current Goal and exposes it in two forms:
      1. As a raw target Vector2D (for building a synthetic RawState).
      2. As a latent target z_goal (for direct comparison to predicted
         latents inside the Cost module) — this is the JEPA-native
         representation, computed by running a synthetic "goal state"
         through the same Encoder used everywhere else.

    Encoding the goal through the SAME encoder as real states is the key
    JEPA detail: cost is computed entirely in latent space, never by
    decoding back to pixels/coordinates.
    """

    def __init__(self, goal: Goal) -> None:
        self.goal: Goal = goal
        self._cached_latent_goal: Optional[torch.Tensor] = None

    def set_goal(self, goal: Goal) -> None:
        """Update the active goal and invalidate any cached latent projection."""
        self.goal = goal
        self._cached_latent_goal = None
        
    def build_goal_raw_state(self, current_obstacle_positions: List[Vector2D], timestep: int) -> RawState:
        """Build a goal state using the current real obstacle positions."""
        return RawState(
            agent_pos=self.goal.target_position,
            obstacle_positions=current_obstacle_positions,
            timestep=timestep,
        )

    def get_latent_goal(
        self,
        encoder: torch.nn.Module,
        current_obstacle_positions: List[Vector2D],
        device: torch.device,
    ) -> torch.Tensor:
        """Generate a dynamically aligned latent goal for the current obstacle layout."""
        raw = self.build_goal_raw_state(current_obstacle_positions=current_obstacle_positions, timestep=0)
        vec = torch.tensor([raw.to_flat_vector()], dtype=torch.float32, device=device)
        with torch.no_grad():
            z_goal = encoder(vec)
        return z_goal