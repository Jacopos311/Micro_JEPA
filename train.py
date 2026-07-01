"""
train.py — end-to-end pipeline for micro-jepa.

Phase 1 (Self-Supervised Data Collection):
    Run the agent with a purely random policy for `EXPLORATION_STEPS`
    steps. No goal, no cost, no planning — this is analogous to how
    large-scale JEPA/SSL vision models are pretrained on unlabeled data
    before ever seeing a downstream task.

Phase 2 (Joint-Embedding Predictive Training):
    Sample transitions from Memory, encode both state and next_state
    with the Encoder, predict next-latent with the World Model, and
    minimize MSE between prediction and (stop-gradient) target latent.
    This single loss trains BOTH the Encoder and World Model jointly —
    the defining trait of a Joint Embedding Predictive Architecture.

Phase 3 (Planning / Inference):
    Freeze both networks. Give the Actor a Goal. At every step, the
    Actor plans via latent-space MPC (Module 5) and the environment
    executes only the resulting action. No further gradient updates
    happen here — all "intelligence" at this stage is planning, not
    learning. This phase is rendered live with matplotlib so the
    planning behavior (goal-seeking + obstacle avoidance) is directly
    observable rather than just printed as coordinates.
"""
from __future__ import annotations
from typing import List, Optional
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from micro_jepa.environment import Environment2D, RawState, Action, Vector2D
from micro_jepa.configurator import Goal, Configurator
from micro_jepa.perception import Encoder
from micro_jepa.world_model import WorldModel
from micro_jepa.cost import CostModule
from micro_jepa.actor import Actor
from micro_jepa.memory import MemoryBuffer

# --------------------------- Hyperparameters --------------------------- #
EXPLORATION_STEPS: int = 8000
TRAINING_EPOCHS: int = 80
BATCH_SIZE: int = 64
LATENT_DIM: int = 16
LEARNING_RATE: float = 1e-3
NUM_OBSTACLES: int = 25
PLANNING_STEPS: int = 150
MPC_CANDIDATES: int = 150
MPC_HORIZON: int = 6
DEVICE: torch.device = torch.device("cpu")

# --------------------------- Visualization config --------------------------- #
GOAL_REACHED_THRESHOLD: float = 0.5
OBSTACLE_DRAW_RADIUS: float = 0.5  # visual radius; matches Obstacle.radius default in environment.py
ANIMATION_PAUSE_SECONDS: float = 0.05


def obstacle_flat_vectors(state: RawState, encoder_input_dim: int) -> List[List[float]]:
    """
    Build one flattened mini-state PER obstacle, padded to encoder_input_dim,
    so we can run each obstacle through the same shared Encoder as the agent
    and obtain z_obstacles for the Cost module. Only the obstacle's own (x,y)
    is meaningful; the rest is zero-padding to match the encoder's fixed
    input width (agent_pos + all obstacle_positions).
    """
    vectors: List[List[float]] = []
    for obs_pos in state.obstacle_positions:
        vec: List[float] = [obs_pos.x, obs_pos.y]
        vec.extend([0.0] * (encoder_input_dim - len(vec)))
        vectors.append(vec)
    return vectors


def run_exploration_phase(env: Environment2D, memory: MemoryBuffer, steps: int) -> None:
    """Phase 1: pure random exploration to collect self-supervised transitions. Text-only."""
    print(f"[Phase 1] Random exploration for {steps} steps (Self-Supervised data collection)...")
    state: RawState = env.reset()
    for i in range(steps):
        action: Action = env.random_action()
        next_state: RawState = env.step(action)
        memory.push(state=state, action=action, next_state=next_state)
        state = next_state
        if (i + 1) % 1000 == 0:
            print(f"  collected {i + 1}/{steps} transitions | buffer size = {len(memory)}")
    print("[Phase 1] Done.\n")


def run_training_phase(
    encoder: Encoder,
    world_model: WorldModel,
    memory: MemoryBuffer,
    epochs: int,
    batch_size: int,
) -> None:
    """Phase 2: joint Encoder + World Model training via latent MSE loss. Text-only."""
    print(f"[Phase 2] Training Encoder + World Model for {epochs} epochs...")
    
    # Use a stable learning rate for the optimizer.
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(world_model.parameters()),
        lr=1e-3,  # A healthy default for these small MLPs
        weight_decay=1e-5
    )
    loss_fn: nn.MSELoss = nn.MSELoss()

    steps_per_epoch: int = max(1, len(memory) // batch_size)

    encoder.train()
    world_model.train()
    for epoch in range(epochs):
        epoch_loss: float = 0.0
        for _ in range(steps_per_epoch):
            batch = memory.sample(batch_size)

            x_t = torch.tensor([t.state.to_flat_vector() for t in batch], dtype=torch.float32, device=DEVICE)
            a_t = torch.tensor([t.action.to_vector() for t in batch], dtype=torch.float32, device=DEVICE)
            x_next = torch.tensor([t.next_state.to_flat_vector() for t in batch], dtype=torch.float32, device=DEVICE)

            z_t = encoder(x_t)
            z_next_target = encoder(x_next).detach()  # STOP-GRADIENT
            z_next_pred = world_model(z_t, a_t)

            # 1. JEPA latent prediction loss.
            latent_loss: torch.Tensor = loss_fn(z_next_pred, z_next_target)

            # 2. Geometric anchoring regularization: the first two latent coordinates
            # should preserve the agent's real (x, y) position.
            geometric_loss: torch.Tensor = loss_fn(z_t[:, :2], x_t[:, :2])

            # Final loss: latent prediction + geometric anchoring.
            loss = latent_loss + geometric_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss: float = epoch_loss / steps_per_epoch
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  epoch {epoch + 1}/{epochs} | total loss = {avg_loss:.6f}")
            
    print("[Phase 2] Done.\n")


class PlanningVisualizer:
    """
    Self-contained matplotlib live-rendering helper for Phase 3 only.

    This class has zero knowledge of latents, encoders, or the World
    Model — it only ever consumes plain floats (positions) that have
    already been extracted from Pydantic models (Vector2D). It never
    touches or bypasses the JEPA architecture; it is purely an
    observation window onto the real Environment2D state, exactly like
    a human watching a robot from outside rather than reading its
    internal activations.
    """

    def __init__(
        self,
        bounds: float,
        goal_position: Vector2D,
        num_obstacles: int,
        configurator: Configurator,
        cost_module: CostModule,
    ) -> None:
        plt.ion()  # interactive mode: enables non-blocking, incrementally-updating figure
        self.fig: Figure
        self.ax: Axes
        self.fig, self.ax = plt.subplots(figsize=(6, 6))
        self.bounds: float = bounds
        self.configurator: Configurator = configurator
        self.cost_module: CostModule = cost_module
        self._is_dragging: bool = False
        self._dragged_artist = None

        self.ax.set_xlim(-bounds, bounds)
        self.ax.set_ylim(-bounds, bounds)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_title("micro-jepa — Phase 3: Latent-Space MPC Planning")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.grid(True, linestyle="--", alpha=0.3)

        # Goal marker: green star, draggable via mouse.
        (self.goal_marker,) = self.ax.plot(
            [goal_position.x],
            [goal_position.y],
            marker="*",
            markersize=22,
            color="green",
            linestyle="None",
            label="Goal",
            zorder=5,
            picker=5,
        )

        # Agent marker: blue dot, position mutated every step via set_data.
        (self.agent_marker,) = self.ax.plot(
            [], [], marker="o", markersize=10, color="blue", linestyle="None", label="Agent", zorder=6
        )

        # Obstacle markers: red circle patches, one per obstacle, re-centered every step.
        self.obstacle_patches: List[Circle] = []
        for _ in range(num_obstacles):
            patch: Circle = Circle((0.0, 0.0), radius=OBSTACLE_DRAW_RADIUS, color="red", alpha=0.6, zorder=4)
            self.ax.add_patch(patch)
            self.obstacle_patches.append(patch)

        # Faint trail of visited agent positions, purely visual, helps show the planned path unfolding.
        self.trail_x: List[float] = []
        self.trail_y: List[float] = []
        (self.trail_line,) = self.ax.plot([], [], color="blue", alpha=0.25, linewidth=1.5, zorder=3)

        self.ax.legend(loc="upper left")
        self.fig.canvas.mpl_connect("pick_event", self.on_pick)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)
        self.fig.canvas.draw()
        plt.pause(ANIMATION_PAUSE_SECONDS)

    def _update_goal_position(self, x: float, y: float) -> None:
        """Clamp target to the plotting bounds and refresh configurator + cost module."""
        x = max(-self.bounds, min(self.bounds, x))
        y = max(-self.bounds, min(self.bounds, y))

        self.goal_marker.set_data([x], [y])
        self.fig.canvas.draw_idle()

        new_goal = Goal(
            target_position=Vector2D(x=float(x), y=float(y)),
            obstacle_safety_radius=self.configurator.goal.obstacle_safety_radius,
            goal_weight=self.configurator.goal.goal_weight,
            obstacle_weight=self.configurator.goal.obstacle_weight,
        )
        self.configurator.set_goal(new_goal)
        self.cost_module.goal_weight = new_goal.goal_weight
        self.cost_module.obstacle_weight = new_goal.obstacle_weight
        self.cost_module.safety_radius = new_goal.obstacle_safety_radius

    def on_pick(self, event) -> None:
        """Start dragging the goal marker when it is picked."""
        if event.artist is self.goal_marker:
            self._is_dragging = True
            self._dragged_artist = event.artist
            self.fig.canvas.draw_idle()

    def on_motion(self, event) -> None:
        """Move the goal marker while the mouse is dragged."""
        if self._is_dragging and event.inaxes is self.ax and event.xdata is not None and event.ydata is not None:
            self._update_goal_position(event.xdata, event.ydata)

    def on_release(self, event) -> None:
        """Stop dragging the goal marker on mouse release."""
        if self._is_dragging:
            self._is_dragging = False
            self._dragged_artist = None
            self.fig.canvas.draw_idle()

    def update(self, agent_pos: Vector2D, obstacle_positions: List[Vector2D], step: int, dist_to_goal: float) -> None:
        """Redraw agent + obstacles + trail for the current real environment state."""
        self.trail_x.append(agent_pos.x)
        self.trail_y.append(agent_pos.y)
        self.trail_line.set_data(self.trail_x, self.trail_y)

        self.agent_marker.set_data([agent_pos.x], [agent_pos.y])

        for patch, obs_pos in zip(self.obstacle_patches, obstacle_positions):
            patch.center = (obs_pos.x, obs_pos.y)

        self.ax.set_title(
            f"micro-jepa — Phase 3: Planning  |  step {step:03d}  |  dist_to_goal={dist_to_goal:.3f}"
        )

        self.fig.canvas.draw_idle()
        plt.pause(ANIMATION_PAUSE_SECONDS)  # yields to the GUI event loop -> real-time, incremental redraw

    def close(self) -> None:
        plt.ioff()
        plt.show()  # final blocking show so the finished plot stays on screen after the script ends


def run_planning_phase(
    env: Environment2D,
    encoder: Encoder,
    world_model: WorldModel,
    configurator: Configurator,
    cost_module: CostModule,
    steps: int,
) -> None:
    """Phase 3: freeze networks, activate MPC Actor to navigate to the goal, rendered live."""
    print(f"[Phase 3] Planning phase: navigating to {configurator.goal.target_position.as_tuple()} ...")
    encoder.eval()
    world_model.eval()

    actor: Actor = Actor(
        encoder=encoder,
        world_model=world_model,
        cost_module=cost_module,
        configurator=configurator,
        num_candidates=MPC_CANDIDATES,
        horizon=MPC_HORIZON,
        device=DEVICE,
    )

    state: RawState = env.reset()
    encoder_input_dim: int = env.state_dim

    visualizer: PlanningVisualizer = PlanningVisualizer(
        bounds=env.bounds,
        goal_position=configurator.goal.target_position,
        num_obstacles=NUM_OBSTACLES,
        configurator=configurator,
        cost_module=cost_module,
    )

    step: int = 0
    try:
        while True:
            obs_vectors = obstacle_flat_vectors(state, encoder_input_dim)
            action: Action = actor.plan(
                raw_state_vector=state.to_flat_vector(),
                obstacle_vectors=obs_vectors,
                num_obstacles=NUM_OBSTACLES,
            )
            state = env.step(action)

            dist_to_goal: float = state.agent_pos.distance_to(configurator.goal.target_position)

            visualizer.update(
                agent_pos=state.agent_pos,
                obstacle_positions=state.obstacle_positions,
                step=step,
                dist_to_goal=dist_to_goal,
            )

            if step % 10 == 0 or dist_to_goal < GOAL_REACHED_THRESHOLD:
                print(
                    f"  step {step:03d} | pos=({state.agent_pos.x:+.2f}, {state.agent_pos.y:+.2f}) "
                    f"| dist_to_goal={dist_to_goal:.3f}"
                )
            if dist_to_goal < GOAL_REACHED_THRESHOLD:
                refreshed_goal = Goal(
                    target_position=Vector2D(
                        x=configurator.goal.target_position.x,
                        y=configurator.goal.target_position.y,
                    ),
                    obstacle_safety_radius=configurator.goal.obstacle_safety_radius,
                    goal_weight=configurator.goal.goal_weight,
                    obstacle_weight=configurator.goal.obstacle_weight,
                )
                configurator.set_goal(refreshed_goal)
                cost_module.goal_weight = refreshed_goal.goal_weight
                cost_module.obstacle_weight = refreshed_goal.obstacle_weight
                cost_module.safety_radius = refreshed_goal.obstacle_safety_radius
                print(f"[Phase 3] GOAL REACHED at step {step}!")

            step += 1
    finally:
        # Keep the final frame on screen regardless of how the loop ended (goal reached, max steps,
        # or an interrupt), so the person can see the finished trajectory.
        visualizer.close()


def main() -> None:
    env: Environment2D = Environment2D(bounds=10.0, num_obstacles=NUM_OBSTACLES, seed=42)
    memory: MemoryBuffer = MemoryBuffer(capacity=20000)

    encoder: Encoder = Encoder(input_dim=env.state_dim, latent_dim=LATENT_DIM).to(DEVICE)
    world_model: WorldModel = WorldModel(latent_dim=LATENT_DIM, action_dim=2).to(DEVICE)

    goal: Goal = Goal(
        target_position=Vector2D(x=7.0, y=7.0),
        obstacle_safety_radius=4.0,
        goal_weight=10.0,
        obstacle_weight=7.0,
    )
    configurator: Configurator = Configurator(goal=goal)
    cost_module: CostModule = CostModule(
        goal_weight=goal.goal_weight,
        obstacle_weight=goal.obstacle_weight,
        safety_radius=goal.obstacle_safety_radius,
    )

    run_exploration_phase(env=env, memory=memory, steps=EXPLORATION_STEPS)
    run_training_phase(encoder=encoder, world_model=world_model, memory=memory, epochs=TRAINING_EPOCHS, batch_size=BATCH_SIZE)
    run_planning_phase(
        env=env,
        encoder=encoder,
        world_model=world_model,
        configurator=configurator,
        cost_module=cost_module,
        steps=PLANNING_STEPS,
    )


if __name__ == "__main__":
    main()