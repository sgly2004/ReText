from __future__ import annotations

import json

from anthropic import Anthropic

TOKEN_THRESHOLD = 80_000
COMPACT_KEEP_RECENT = 4  # keep last N message pairs when compacting


def agent_loop(
    prompt: str,
    tools: list[dict],
    handlers: dict,
    messages: list[dict],
    client: Anthropic,
    model: str,
    max_rounds: int = 30,
) -> str:
    """
    Standard Anthropic tool-use loop.

    - Single implementation shared by all phases (PARSE/PLAN/LOCALIZE/EXECUTE/LEAD).
    - Runs until stop_reason != 'tool_use' or max_rounds is reached.
    - Applies microcompact before each LLM call to prevent context overflow.
    - Does NOT mutate the caller's `messages` list.
    """
    messages = list(messages)  # defensive copy

    for _ in range(max_rounds):
        _maybe_compact(messages, client, model, prompt)

        kwargs: dict = dict(
            model=model,
            max_tokens=8096,
            system=prompt,
            # Shallow copy so callers/mocks see a snapshot per request (list grows after).
            messages=list(messages),
        )
        if tools:
            kwargs["tools"] = tools

        response = client.messages.create(**kwargs)
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            for block in response.content:
                if hasattr(block, "text"):
                    return block.text
            return ""

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            handler = handlers.get(block.name)
            if handler is None:
                result = {"error": f"Unknown tool: '{block.name}'"}
            else:
                try:
                    result = handler(**block.input)
                except Exception as exc:
                    result = {"error": str(exc)}
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(result, ensure_ascii=False, default=str),
                }
            )

        messages.append({"role": "user", "content": tool_results})

    return f"[agent_loop: max_rounds ({max_rounds}) reached without final response]"


def _maybe_compact(
    messages: list[dict], client: Anthropic, model: str, system: str
) -> None:
    """
    If estimated token count exceeds TOKEN_THRESHOLD, summarize older messages.
    Keeps the COMPACT_KEEP_RECENT most recent message pairs intact.
    """
    total_chars = sum(len(json.dumps(m, default=str)) for m in messages)
    if total_chars / 4 < TOKEN_THRESHOLD:
        return
    keep = COMPACT_KEEP_RECENT * 2  # user+assistant pairs
    if len(messages) <= keep + 2:
        return

    to_summarize = messages[:-keep]
    recent = messages[-keep:]

    summary_resp = client.messages.create(
        model=model,
        max_tokens=1024,
        system=(
            "Summarize the following conversation, preserving all key decisions, "
            "tool call results, node IDs, task IDs, and commit hashes exactly."
        ),
        messages=[{"role": "user", "content": json.dumps(to_summarize, default=str)}],
    )
    summary = summary_resp.content[0].text

    messages.clear()
    messages.append(
        {
            "role": "user",
            "content": f"[Conversation summary — treat as ground truth]:\n{summary}",
        }
    )
    messages.append(
        {
            "role": "assistant",
            "content": "Understood. I have the full context from the summary above.",
        }
    )
    messages.extend(recent)
