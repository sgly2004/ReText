from __future__ import annotations
from enum import Enum, auto


class State(Enum):
    IDLE = auto()
    PARSE = auto()
    PLAN = auto()
    LOCALIZE = auto()
    EXECUTE = auto()


VALID_TRANSITIONS: dict[State, set[State]] = {
    State.IDLE:     {State.PARSE},
    State.PARSE:    {State.PLAN, State.IDLE},
    State.PLAN:     {State.LOCALIZE, State.IDLE},
    State.LOCALIZE: {State.EXECUTE, State.PLAN},
    State.EXECUTE:  {State.LOCALIZE, State.IDLE},
}


class InvalidTransitionError(Exception):
    pass


class StateMachine:
    def __init__(self) -> None:
        self.state = State.IDLE

    def transition(self, target: State) -> None:
        allowed = VALID_TRANSITIONS.get(self.state, set())
        if target not in allowed:
            raise InvalidTransitionError(
                f"Cannot transition from {self.state.name} to {target.name}. "
                f"Allowed: {[s.name for s in allowed]}"
            )
        self.state = target
