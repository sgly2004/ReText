"""
Anthropic-compatible client backed by an OpenAI-compatible endpoint.

Translates the Anthropic SDK call signature used by agent_loop:
  client.messages.create(model, max_tokens, system, messages, tools?)
into OpenAI chat-completions format, and converts the response back.

This lets agent.py stay unchanged while routing to any OpenAI-compatible
provider (MiniMax, Together, Groq, local vLLM, etc.).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, List, Optional


# ── Fake Anthropic response types ────────────────────────────────────────────

@dataclass
class TextBlock:
    text: str
    type: str = "text"


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict
    type: str = "tool_use"


@dataclass
class FakeResponse:
    content: List[Any]
    stop_reason: str


# ── Message conversion helpers ────────────────────────────────────────────────

def _to_openai_messages(system: str, messages: list) -> list:
    """Convert Anthropic-format messages to OpenAI-format messages."""
    result: list = [{"role": "system", "content": system}]

    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        if role == "user":
            if isinstance(content, list):
                # Tool results from a prior assistant turn
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "tool_result":
                        result.append({
                            "role": "tool",
                            "tool_call_id": item["tool_use_id"],
                            "content": item.get("content", ""),
                        })
                    else:
                        result.append({"role": "user", "content": str(item)})
            else:
                result.append({"role": "user", "content": content})

        elif role == "assistant":
            if isinstance(content, list):
                # Anthropic content block list → OpenAI assistant message
                text_parts: list[str] = []
                tool_calls: list[dict] = []
                for block in content:
                    btype = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
                    if btype == "text":
                        t = getattr(block, "text", None) or (block.get("text", "") if isinstance(block, dict) else "")
                        text_parts.append(t)
                    elif btype == "tool_use":
                        bid = getattr(block, "id", None) or (block.get("id") if isinstance(block, dict) else "")
                        bname = getattr(block, "name", None) or (block.get("name") if isinstance(block, dict) else "")
                        binput = getattr(block, "input", None) or (block.get("input", {}) if isinstance(block, dict) else {})
                        tool_calls.append({
                            "id": bid,
                            "type": "function",
                            "function": {
                                "name": bname,
                                "arguments": json.dumps(binput, ensure_ascii=False),
                            },
                        })

                oai_msg: dict = {"role": "assistant", "content": " ".join(text_parts) or None}
                if tool_calls:
                    oai_msg["tool_calls"] = tool_calls
                result.append(oai_msg)
            else:
                result.append({"role": "assistant", "content": content})

    return result


def _to_openai_tools(tools: list) -> list:
    """Convert Anthropic tool definitions (input_schema) to OpenAI function format."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", {"type": "object", "properties": {}, "required": []}),
            },
        }
        for t in tools
    ]


def _from_openai_response(oai_resp: Any) -> FakeResponse:
    """Convert OpenAI chat completion response to fake Anthropic response."""
    choice = oai_resp.choices[0]
    msg = choice.message
    finish = choice.finish_reason

    content: list = []
    if msg.content:
        content.append(TextBlock(text=msg.content))

    for tc in (msg.tool_calls or []):
        try:
            input_data = json.loads(tc.function.arguments)
        except Exception:
            input_data = {}
        content.append(ToolUseBlock(id=tc.id, name=tc.function.name, input=input_data))

    stop_reason = "tool_use" if finish == "tool_calls" else "end_turn"
    return FakeResponse(content=content, stop_reason=stop_reason)


# ── Compatible client ─────────────────────────────────────────────────────────

class CompatMessages:
    """Drop-in replacement for anthropic.resources.Messages."""

    def __init__(self, openai_client: Any, model_override: str) -> None:
        self._client = openai_client
        self._model = model_override

    def create(
        self,
        model: str,
        max_tokens: int,
        system: str,
        messages: list,
        tools: Optional[list] = None,
        **_kwargs: Any,
    ) -> FakeResponse:
        oai_messages = _to_openai_messages(system, messages)

        call_kw: dict = {
            "model": self._model or model,
            "max_tokens": max_tokens,
            "messages": oai_messages,
        }
        if tools:
            call_kw["tools"] = _to_openai_tools(tools)

        oai_resp = self._client.chat.completions.create(**call_kw)
        return _from_openai_response(oai_resp)


class CompatClient:
    """Anthropic-compatible client backed by OpenAI SDK.

    Usage:
        from openai import OpenAI
        from core.llm_compat import CompatClient
        oai = OpenAI(base_url="https://...", api_key="...")
        client = CompatClient(oai, model="your-model")
        # Then pass client to agent_loop as usual.
    """

    def __init__(self, openai_client: Any, model: str) -> None:
        self.messages = CompatMessages(openai_client, model)
        self._openai_client = openai_client

    def __getattr__(self, name: str) -> Any:
        return getattr(self._openai_client, name)
