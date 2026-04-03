import json
from unittest.mock import MagicMock

from core.agent import agent_loop


def _make_client(responses):
    """Build a mock Anthropic client that returns pre-defined responses in order."""
    client = MagicMock()
    client.messages.create.side_effect = responses
    return client


def _text_response(text):
    """Build a mock response with stop_reason='end_turn' and text content."""
    block = MagicMock()
    block.type = "text"
    block.text = text
    resp = MagicMock()
    resp.stop_reason = "end_turn"
    resp.content = [block]
    return resp


def _tool_response(tool_name, tool_id, tool_input, follow_up_text):
    tool_block = MagicMock()
    tool_block.type = "tool_use"
    tool_block.name = tool_name
    tool_block.id = tool_id
    tool_block.input = tool_input

    resp1 = MagicMock()
    resp1.stop_reason = "tool_use"
    resp1.content = [tool_block]

    return resp1, _text_response(follow_up_text)


def test_agent_loop_simple_text_response():
    client = _make_client([_text_response("Hello, I am done.")])
    result = agent_loop(
        prompt="You are a test agent.",
        tools=[],
        handlers={},
        messages=[{"role": "user", "content": "Say hello."}],
        client=client,
        model="test-model",
    )
    assert result == "Hello, I am done."
    assert client.messages.create.call_count == 1


def test_agent_loop_single_tool_call():
    tool_resp, final_resp = _tool_response(
        "my_tool", "tool_123", {"arg": "value"}, "Tool result received."
    )
    client = _make_client([tool_resp, final_resp])

    called_with = {}

    def my_handler(**kw):
        called_with.update(kw)
        return {"result": "ok"}

    result = agent_loop(
        prompt="Use the tool.",
        tools=[{"name": "my_tool", "input_schema": {}}],
        handlers={"my_tool": my_handler},
        messages=[{"role": "user", "content": "Go."}],
        client=client,
        model="test-model",
    )
    assert result == "Tool result received."
    assert called_with == {"arg": "value"}
    assert client.messages.create.call_count == 2


def test_agent_loop_unknown_tool_returns_error():
    tool_resp, final_resp = _tool_response(
        "unknown_tool", "tid_x", {}, "OK, got error."
    )
    client = _make_client([tool_resp, final_resp])

    result = agent_loop(
        prompt="p",
        tools=[],
        handlers={},
        messages=[{"role": "user", "content": "Go."}],
        client=client,
        model="test-model",
    )
    assert client.messages.create.call_count == 2
    second_call_messages = client.messages.create.call_args_list[1][1]["messages"]
    last_user_msg = second_call_messages[-1]
    assert last_user_msg["role"] == "user"
    result_content = last_user_msg["content"]
    assert any(
        "error" in json.loads(r["content"]).get("error", "")
        or "Unknown" in json.loads(r["content"]).get("error", "")
        for r in result_content
    )


def test_agent_loop_max_rounds():
    tool_block = MagicMock()
    tool_block.type = "tool_use"
    tool_block.name = "loop_tool"
    tool_block.id = "t_loop"
    tool_block.input = {}
    resp = MagicMock()
    resp.stop_reason = "tool_use"
    resp.content = [tool_block]

    client = _make_client([resp] * 100)

    result = agent_loop(
        prompt="p",
        tools=[],
        handlers={"loop_tool": lambda **_: {}},
        messages=[{"role": "user", "content": "Go."}],
        client=client,
        model="test-model",
        max_rounds=3,
    )
    assert "max_rounds" in result
    assert client.messages.create.call_count == 3


def test_agent_loop_handler_exception_becomes_error():
    tool_resp, final_resp = _tool_response(
        "bad_tool", "tid_1", {}, "Handled the error."
    )
    client = _make_client([tool_resp, final_resp])

    def bad_handler(**_):
        raise RuntimeError("Something went wrong")

    result = agent_loop(
        prompt="p",
        tools=[{"name": "bad_tool", "input_schema": {}}],
        handlers={"bad_tool": bad_handler},
        messages=[{"role": "user", "content": "Go."}],
        client=client,
        model="test-model",
    )
    assert client.messages.create.call_count == 2
    second_messages = client.messages.create.call_args_list[1][1]["messages"]
    last_user_content = second_messages[-1]["content"]
    result_json = json.loads(last_user_content[0]["content"])
    assert "error" in result_json


def test_agent_loop_messages_accumulate():
    tool_resp, final_resp = _tool_response("t", "id1", {}, "Done.")
    client = _make_client([tool_resp, final_resp])
    initial_messages = [{"role": "user", "content": "Start."}]

    agent_loop(
        prompt="p",
        tools=[],
        handlers={"t": lambda **_: {}},
        messages=initial_messages,
        client=client,
        model="test-model",
    )
    # Original messages list must NOT be mutated
    assert len(initial_messages) == 1
