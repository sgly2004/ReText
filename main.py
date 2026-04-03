#!/usr/bin/env python3
"""Dendrite-v2 — REPL / CLI entry point."""
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Callable, Optional

from anthropic import Anthropic
from dotenv import load_dotenv

from core.agent import agent_loop
from core.gate import Gate
from core.phase_configs import PHASE_CONFIGS, make_all_handlers
from core.session import Session
from core.state_machine import State, StateMachine
from tools.task_ops import TaskManager
import prompts.lead as _lead

load_dotenv()


# ── Lead Agent tool schemas ──────────────────────────────────────────────────

_LEAD_TOOLS = [
    {
        "name": "transition",
        "description": (
            "Spawn a sub-agent for the given phase. Returns the sub-agent's summary string. "
            "Optionally pass task_id (for LOCALIZE/EXECUTE) and feedback (for retries)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "target_state": {
                    "type": "string",
                    "enum": ["PARSE", "PLAN", "LOCALIZE", "EXECUTE"],
                },
                "task_id": {"type": "string", "description": "Required for LOCALIZE and EXECUTE"},
                "feedback": {"type": "string", "description": "Human feedback for retry"},
            },
            "required": ["target_state"],
        },
    },
    {
        "name": "emit_request",
        "description": (
            "Present a phase-completion summary to the human and wait for approval. "
            "Returns {accepted: bool, feedback: str}."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "phase": {"type": "string"},
                "summary": {"type": "string"},
            },
            "required": ["phase", "summary"],
        },
    },
    {
        "name": "task_list",
        "description": "List all EditTasks and their current status.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "task_update",
        "description": "Update a task's status field.",
        "input_schema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"},
                "status": {"type": "string", "enum": ["pending", "localized", "in_progress", "done", "failed"]},
            },
            "required": ["task_id", "status"],
        },
    },
]


# ── Core run_session ─────────────────────────────────────────────────────────

def run_session(
    article_text: str,
    revision_request: str,
    auto_accept: bool = True,
    workdir: Path | None = None,
    client: Anthropic | None = None,
    model: str | None = None,
    on_event: Optional[Callable[[dict], None]] = None,
) -> Session:
    workdir = workdir or Path.cwd()
    client = client or Anthropic()
    model = model or os.environ.get("MODEL_ID", "claude-3-5-sonnet-20241022")

    _emit = on_event if on_event is not None else lambda _: None

    session = Session(article_text=article_text, workdir=workdir)
    gate = Gate(auto_accept=auto_accept)
    sm = StateMachine()
    task_manager = TaskManager(workdir / ".tasks")
    all_handlers = make_all_handlers(session, task_manager, client, model)

    def _emit_tasks() -> None:
        _emit({
            "type": "task_update",
            "tasks": [
                {
                    "task_id": t.task_id,
                    "description": t.description,
                    "status": t.status.value,
                    "ops_hint": t.ops_hint,
                    "target_nodes": t.target_nodes,
                }
                for t in task_manager.list_all()
            ],
        })

    def handle_transition(target_state: str, task_id: str = "", feedback: str = "") -> str:
        state = State[target_state]
        sm.transition(state)
        _emit({"type": "phase_change", "state": target_state})

        prompt, phase_tools = PHASE_CONFIGS[state]
        tool_names = {t["name"] for t in phase_tools}
        phase_handlers = {k: v for k, v in all_handlers.items() if k in tool_names}

        if target_state == "PARSE":
            article_len = len(session.article_text)
            if feedback:
                init_content = (
                    f"[Lead feedback]: {feedback}\n\n"
                    f"文章已载入（{article_len} 字符）。请重新解析文章结构。"
                )
            else:
                init_content = (
                    f"文章已载入（{article_len} 字符）。"
                    f"{'请调用 parse_from_text() 开始解析。' if article_len <= 20_000 else '文章较长，请先调用 split_article()，再逐块 parse_chunk()，最后 merge_chunks() + reconcile_boundaries()。'}"
                )
        elif target_state == "PLAN":
            init_content = f"修改需求：{revision_request}\n\n请阅读文档树轮廓，为上述修改需求创建 EditTask 列表。"
            if feedback:
                init_content = f"[Lead feedback]: {feedback}\n\n" + init_content
        else:
            init_content = revision_request
            if feedback:
                init_content = f"[Lead feedback]: {feedback}\n\n[Original request]: {revision_request}"
            if task_id:
                init_content += f"\n\n[Focus task_id]: {task_id}"

        summary = agent_loop(
            prompt=prompt,
            tools=phase_tools,
            handlers=phase_handlers,
            messages=[{"role": "user", "content": init_content}],
            client=client,
            model=model,
        )
        _emit_tasks()
        return summary

    def handle_emit_request(phase: str, summary: str) -> dict:
        _emit({"type": "gate_request", "phase": phase, "summary": summary})
        accepted, feedback = gate.emit_request(phase, summary)
        return {"accepted": accepted, "feedback": feedback}

    def handle_task_list(**_) -> list:
        return [
            {
                "task_id": t.task_id,
                "description": t.description,
                "status": t.status.value,
                "ops_hint": t.ops_hint,
                "target_nodes": t.target_nodes,
            }
            for t in task_manager.list_all()
        ]

    def handle_task_update(task_id: str, status: str, **_) -> dict:
        task = task_manager.update(task_id=task_id, status=status)
        if task is None:
            return {"error": f"Task '{task_id}' not found."}
        result = {"task_id": task.task_id, "status": task.status.value}
        _emit_tasks()
        return result

    lead_handlers = {
        "transition": lambda **kw: handle_transition(**kw),
        "emit_request": lambda **kw: handle_emit_request(**kw),
        "task_list": handle_task_list,
        "task_update": lambda **kw: handle_task_update(**kw),
    }

    agent_loop(
        prompt=_lead.LEAD,
        tools=_LEAD_TOOLS,
        handlers=lead_handlers,
        messages=[{
            "role": "user",
            "content": (
                f"Article loaded ({len(article_text)} chars). "
                f"Revision request: {revision_request}"
            ),
        }],
        client=client,
        model=model,
    )

    _emit({"type": "done", "article_text": session.article_text})
    return session


# ── REPL ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("Dendrite-v2 Document Modifier")
    print("=" * 40)

    article_input = input("Article file path (or paste text): ").strip()
    if Path(article_input).exists():
        article_text = Path(article_input).read_text(encoding="utf-8")
        print(f"Loaded {len(article_text)} chars from {article_input}")
    else:
        article_text = article_input

    revision_request = input("Revision request: ").strip()
    auto_str = input("Auto-accept mode? (y/n, default y): ").strip().lower()
    auto_accept = auto_str != "n"

    session = run_session(
        article_text=article_text,
        revision_request=revision_request,
        auto_accept=auto_accept,
    )
    print("\n=== Modified article ===")
    print(session.article_text)


if __name__ == "__main__":
    main()
