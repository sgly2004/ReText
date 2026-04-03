import io
import pytest
from core.state_machine import State, StateMachine, InvalidTransitionError
from core.gate import Gate


# --- StateMachine ---

def test_initial_state_is_idle():
    sm = StateMachine()
    assert sm.state == State.IDLE


def test_valid_transition_idle_to_parse():
    sm = StateMachine()
    sm.transition(State.PARSE)
    assert sm.state == State.PARSE


def test_valid_transition_parse_to_plan():
    sm = StateMachine()
    sm.transition(State.PARSE)
    sm.transition(State.PLAN)
    assert sm.state == State.PLAN


def test_valid_transition_plan_to_localize():
    sm = StateMachine()
    sm.transition(State.PARSE)
    sm.transition(State.PLAN)
    sm.transition(State.LOCALIZE)
    assert sm.state == State.LOCALIZE


def test_valid_transition_localize_to_execute():
    sm = StateMachine()
    sm.transition(State.PARSE)
    sm.transition(State.PLAN)
    sm.transition(State.LOCALIZE)
    sm.transition(State.EXECUTE)
    assert sm.state == State.EXECUTE


def test_valid_transition_execute_to_idle():
    sm = StateMachine()
    sm.transition(State.PARSE)
    sm.transition(State.PLAN)
    sm.transition(State.LOCALIZE)
    sm.transition(State.EXECUTE)
    sm.transition(State.IDLE)
    assert sm.state == State.IDLE


def test_valid_backtrack_localize_to_plan():
    sm = StateMachine()
    sm.transition(State.PARSE)
    sm.transition(State.PLAN)
    sm.transition(State.LOCALIZE)
    sm.transition(State.PLAN)   # backtrack
    assert sm.state == State.PLAN


def test_valid_backtrack_execute_to_localize():
    sm = StateMachine()
    sm.transition(State.PARSE)
    sm.transition(State.PLAN)
    sm.transition(State.LOCALIZE)
    sm.transition(State.EXECUTE)
    sm.transition(State.LOCALIZE)   # backtrack
    assert sm.state == State.LOCALIZE


def test_invalid_transition_raises():
    sm = StateMachine()
    with pytest.raises(InvalidTransitionError):
        sm.transition(State.EXECUTE)   # can't jump from IDLE to EXECUTE


def test_invalid_transition_idle_to_plan_raises():
    sm = StateMachine()
    with pytest.raises(InvalidTransitionError):
        sm.transition(State.PLAN)


def test_transition_to_same_state_raises():
    sm = StateMachine()
    sm.transition(State.PARSE)
    with pytest.raises(InvalidTransitionError):
        sm.transition(State.PARSE)


# --- Gate ---

def test_gate_auto_accept_returns_true():
    gate = Gate(auto_accept=True)
    accepted, feedback = gate.emit_request("PARSE", "Parsed OK")
    assert accepted is True
    assert feedback == ""


def test_gate_manual_accept(monkeypatch):
    gate = Gate(auto_accept=False)
    monkeypatch.setattr("builtins.input", lambda _: "accept")
    accepted, feedback = gate.emit_request("PLAN", "3 tasks created")
    assert accepted is True
    assert feedback == ""


def test_gate_manual_reject_with_feedback(monkeypatch):
    gate = Gate(auto_accept=False)
    responses = iter(["reject: third task is wrong"])
    monkeypatch.setattr("builtins.input", lambda _: next(responses))
    accepted, feedback = gate.emit_request("PLAN", "3 tasks")
    assert accepted is False
    assert "third task is wrong" in feedback
