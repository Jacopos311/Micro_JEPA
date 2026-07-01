"""
2D continuous environment with a controllable agent and moving obstacles.
This is the "world" the JEPA agent must learn to predict — NOT the JEPA
architecture itself. JEPA never sees this code directly; it only sees
the states this environment emits, exactly like a real agent only sees
pixels/sensors rather than ground-truth physics.
"""
from __future__ import annotations
import math
import random
from typing import List
from pydantic import BaseModel, Field


class Vector2D(BaseModel):
    """A strictly-typed 2D vector used for positions, velocities, actions."""
    x: float
    y: float

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)

    def distance_to(self, other: "Vector2D") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def __add__(self, other: "Vector2D") -> "Vector2D":
        return Vector2D(x=self.x + other.x, y=self.y + other.y)

    def clamped(self, lo: float, hi: float) -> "Vector2D":
        return Vector2D(x=max(lo, min(hi, self.x)), y=max(lo, min(hi, self.y)))


class Obstacle(BaseModel):
    """A moving circular obstacle. Motion is deterministic-but-nontrivial
    (sinusoidal), giving the World Model real 'physics' to learn instead
    of pure noise."""
    center: Vector2D
    radius: float = 0.5
    phase: float = Field(default_factory=lambda: random.uniform(0, 2 * math.pi))
    amplitude: float = 1.5
    frequency: float = 0.05
    axis: str = "x"  # oscillates along "x" or "y"

    def step(self, t: int) -> None:
        """Advance obstacle position deterministically as a function of time."""
        offset = self.amplitude * math.sin(self.frequency * t + self.phase)
        if self.axis == "x":
            self.center = Vector2D(x=offset, y=self.center.y)
        else:
            self.center = Vector2D(x=self.center.x, y=offset)


class RawState(BaseModel):
    """The raw, low-level observation emitted by the environment.
    This is the 'x' in JEPA's encoder Enc(x) -> latent z.
    Deliberately unstructured/flat, mirroring raw sensor readings."""
    agent_pos: Vector2D
    obstacle_positions: List[Vector2D]
    timestep: int

    def to_flat_vector(self) -> List[float]:
        """Flatten into a fixed-size numeric vector for the encoder MLP."""
        flat: List[float] = [self.agent_pos.x, self.agent_pos.y]
        for obs in self.obstacle_positions:
            flat.extend([obs.x, obs.y])
        return flat


class Action(BaseModel):
    """A single-step velocity/displacement command issued by the Actor.
    This is the 'a' in JEPA's predictor Pred(z_t, a_t) -> z_{t+1}."""
    dx: float = Field(ge=-1.0, le=1.0)
    dy: float = Field(ge=-1.0, le=1.0)

    def to_vector(self) -> List[float]:
        return [self.dx, self.dy]


class Environment2D:
    """
    A bounded 2D world. The agent moves by (dx, dy) each step; obstacles
    move independently according to their own dynamics. The environment
    is intentionally simple (no gravity, no collision physics beyond
    boundary clamping) so a small MLP World Model can actually learn it
    from a few thousand random-exploration steps.
    """

    def __init__(
        self,
        bounds: float = 10.0,
        num_obstacles: int = 3,
        step_scale: float = 0.5,
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            random.seed(seed)
        self.bounds: float = bounds
        self.step_scale: float = step_scale
        self.t: int = 0
        self.agent_pos: Vector2D = Vector2D(x=0.0, y=0.0)
        self.obstacles: List[Obstacle] = [
            Obstacle(
                center=Vector2D(
                    x=random.uniform(-bounds, bounds),
                    y=random.uniform(-bounds, bounds),
                ),
                axis=random.choice(["x", "y"]),
                amplitude=random.uniform(1.0, bounds * 0.6),
                frequency=random.uniform(0.02, 0.08),
            )
            for _ in range(num_obstacles)
        ]

    def reset(self) -> RawState:
        """Reset agent to origin; obstacles keep their phases (world persists)."""
        self.agent_pos = Vector2D(x=0.0, y=0.0)
        return self._get_state()

    def step(self, action: Action) -> RawState:
        """Apply an action, advance obstacle dynamics, return new raw state."""
        delta = Vector2D(x=action.dx * self.step_scale, y=action.dy * self.step_scale)
        self.agent_pos = (self.agent_pos + delta).clamped(-self.bounds, self.bounds)
        self.t += 1
        for obs in self.obstacles:
            obs.step(self.t)
        return self._get_state()

    def random_action(self) -> Action:
        """Sample a uniformly random action — used for SSL exploration
        and for candidate rollouts inside the MPC Actor."""
        return Action(dx=random.uniform(-1.0, 1.0), dy=random.uniform(-1.0, 1.0))

    def _get_state(self) -> RawState:
        return RawState(
            agent_pos=self.agent_pos,
            obstacle_positions=[o.center for o in self.obstacles],
            timestep=self.t,
        )

    @property
    def state_dim(self) -> int:
        """Dimensionality of the flattened raw state vector (agent + obstacles)."""
        return 2 + 2 * len(self.obstacles)