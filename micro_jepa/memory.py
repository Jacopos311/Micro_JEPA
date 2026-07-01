"""
Module 6: Memory (Short-Term Transition Buffer).

A minimal replay buffer holding recent (x_t, a_t, x_{t+1}) transitions
collected during the self-supervised random exploration phase. Unlike an
RL replay buffer, transitions here carry NO reward and NO value target —
just raw state pairs plus the action that connected them, which is all
the JEPA training loss (predict z_{t+1} from z_t, a_t) needs.

A bounded deque is used rather than an unbounded list so the buffer
naturally forgets very old exploration data on long runs, keeping
memory usage flat.
"""
from __future__ import annotations
from collections import deque
from typing import Deque, List
import random
from pydantic import BaseModel, ConfigDict

from micro_jepa.environment import RawState, Action


class Transition(BaseModel):
    """A single self-supervised training example: state, action, next-state."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    state: RawState
    action: Action
    next_state: RawState


class MemoryBuffer:
    """Fixed-capacity FIFO buffer of Transitions with uniform-random batch sampling."""

    def __init__(self, capacity: int = 20000) -> None:
        self.capacity: int = capacity
        self.buffer: Deque[Transition] = deque(maxlen=capacity)

    def push(self, state: RawState, action: Action, next_state: RawState) -> None:
        self.buffer.append(Transition(state=state, action=action, next_state=next_state))

    def sample(self, batch_size: int) -> List[Transition]:
        """Uniform random minibatch sample (i.i.d.-ish, standard for SSL prediction losses)."""
        actual_size: int = min(batch_size, len(self.buffer))
        return random.sample(self.buffer, actual_size)

    def __len__(self) -> int:
        return len(self.buffer)