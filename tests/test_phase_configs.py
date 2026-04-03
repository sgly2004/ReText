from core.state_machine import State
from core.phase_configs import PHASE_CONFIGS, make_all_handlers
from core.session import Session
from tools.task_ops import TaskManager
from pathlib import Path
from unittest.mock import MagicMock


def test_all_states_have_config():
    for state in [State.PARSE, State.PLAN, State.LOCALIZE, State.EXECUTE]:
        assert state in PHASE_CONFIGS, f"Missing config for {state}"


def test_each_config_has_prompt_and_tools():
    for state, (prompt, tools) in PHASE_CONFIGS.items():
        assert isinstance(prompt, str), f"Prompt for {state} must be a str"
        assert len(prompt) > 100, f"Prompt for {state} seems too short"
        assert isinstance(tools, list), f"Tools for {state} must be a list"
        assert len(tools) > 0, f"Tools list for {state} is empty"


def test_each_tool_has_name_and_schema():
    for state, (_, tools) in PHASE_CONFIGS.items():
        for tool in tools:
            assert "name" in tool, f"Tool in {state} missing 'name'"
            assert "input_schema" in tool, f"Tool '{tool.get('name')}' missing 'input_schema'"


def test_parse_phase_has_parse_from_text():
    _, tools = PHASE_CONFIGS[State.PARSE]
    names = {t["name"] for t in tools}
    assert "parse_from_text" in names


def test_plan_phase_has_tree_read_and_task_ops():
    _, tools = PHASE_CONFIGS[State.PLAN]
    names = {t["name"] for t in tools}
    assert "get_tree_outline" in names
    assert "task_create" in names


def test_localize_phase_has_expand():
    _, tools = PHASE_CONFIGS[State.LOCALIZE]
    names = {t["name"] for t in tools}
    assert "expand" in names
    assert "get_tree_outline" in names
    assert "task_update" in names


def test_execute_phase_has_write_and_git():
    _, tools = PHASE_CONFIGS[State.EXECUTE]
    names = {t["name"] for t in tools}
    assert "delete" in names
    assert "insert" in names
    assert "git_commit" in names
    assert "task_update" in names
    assert "get_node_content" in names


def test_make_all_handlers_returns_dict(tmp_path):
    session = Session(article_text="test", workdir=tmp_path)
    task_manager = TaskManager(tmp_path / ".tasks")
    client = MagicMock()
    handlers = make_all_handlers(session, task_manager, client, "test-model")
    assert isinstance(handlers, dict)
    expected_keys = {
        "get_tree_outline", "get_node_meta", "get_node_content",
        "parse_from_text", "expand",
        "delete", "insert", "move", "split", "merge",
        "task_create", "task_update", "task_list", "task_get",
        "git_commit", "git_revert", "git_log",
    }
    assert expected_keys.issubset(set(handlers.keys()))
