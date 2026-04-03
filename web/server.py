"""Dendrite-v2 Web Server — FastAPI + SSE."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

# Allow importing from Dendrite-v2 root
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

load_dotenv(_ROOT / ".env")

from core.phase_configs import make_all_handlers
from core.session import Session
from tools.task_ops import TaskManager

app = FastAPI(title="Dendrite-v2")

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ── In-memory session registry ────────────────────────────────────────────────

_sessions: dict[str, dict[str, Any]] = {}
# {session_id: {"queue": asyncio.Queue, "done": bool}}


# ── Mutation ops that trigger tree snapshots ──────────────────────────────────

MUTATION_OPS = {
    "parse_from_text", "merge_chunks",          # whole-tree writes
    "reconcile_boundaries",                      # post-merge boundary fix (also mutates tree)
    "parse_chunk",                               # chunk sub-tree write (snapshot after each)
    "expand",                                    # in-place tree expand
    "delete", "insert", "move", "split", "merge",  # atomic edit ops
}

# Friendly names for log output
_OP_NAMES = {
    "parse_from_text": "解析文章",
    "split_article":   "切分文章",
    "parse_chunk":     "解析分块",
    "merge_chunks":          "合并分块树",
    "reconcile_boundaries":  "修复切分边界",
    "expand":          "展开节点",
    "delete":          "删除节点",
    "insert":          "插入节点",
    "move":            "移动节点",
    "split":           "分割节点",
    "merge":           "合并节点",
    "transition":      "切换阶段",
    "emit_request":    "提交检查点",
    "task_create":     "创建任务",
    "task_update":     "更新任务",
    "task_list":       "查询任务列表",
    "git_commit":      "提交 Git",
    "git_revert":      "回滚 Git",
    "git_log":         "查看 Git 日志",
    "get_tree_outline":"读取树概览",
    "get_node_meta":   "读取节点元信息",
    "get_node_content":"读取节点内容",
}


def _log(on_event: Any, level: str, msg: str) -> None:
    on_event({"type": "log", "level": level, "message": msg, "ts": time.strftime("%H:%M:%S")})


# ── Logging Anthropic client wrapper ─────────────────────────────────────────

class _LoggingMessages:
    def __init__(self, messages_api: Any, on_event: Any, model: str) -> None:
        self._api = messages_api
        self._on_event = on_event
        self._model = model
        self._call_count = 0

    def create(self, **kwargs: Any) -> Any:
        self._call_count += 1
        system_snippet = (kwargs.get("system") or "")[:60].replace("\n", " ")
        _log(self._on_event, "llm",
             f"LLM #{self._call_count} → {self._model} | prompt: {system_snippet}…")
        t0 = time.time()
        result = self._api.create(**kwargs)
        elapsed = time.time() - t0
        stop = getattr(result, "stop_reason", "?")
        types = [getattr(b, "type", "?") for b in (result.content or [])]
        _log(self._on_event, "llm",
             f"LLM #{self._call_count} ← {elapsed:.1f}s | stop={stop} | types={types}")
        return result


class _LoggingClient:
    """Thin wrapper around Anthropic client that logs every messages.create call."""

    def __init__(self, client: Any, on_event: Any, model: str) -> None:
        self._client = client
        self.messages = _LoggingMessages(client.messages, on_event, model)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


# ── Handler wrapper: snapshot + log ──────────────────────────────────────────

def _append_snapshot(workdir: Path, snapshot: dict) -> None:
    """Append a tree_snapshot dict to snapshots.jsonl (thread-safe append)."""
    try:
        with open(workdir / "snapshots.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(snapshot, ensure_ascii=False) + "\n")
    except Exception:
        pass  # persistence errors must never crash the agent thread


def _write_session_meta(
    workdir: Path,
    session_id: str,
    started_at: str,
    article_text: str,
    revision_request: str,
    op_count: int,
    status: str,
) -> None:
    meta = {
        "session_id": session_id,
        "started_at": started_at,
        "article_preview": article_text[:120],
        "revision_request": revision_request[:120],
        "op_count": op_count,
        "status": status,
    }
    try:
        with open(workdir / "session_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def _wrap_handlers(
    handlers: dict,
    session: Session,
    on_event: Any,
    round_counter: list[int],
    workdir: Path,
) -> dict:
    """Wrap all handlers to:
    - emit log event before + after every call
    - emit tree_snapshot after mutation ops
    - persist each snapshot to workdir/snapshots.jsonl
    """
    wrapped = {}
    for name, fn in handlers.items():
        is_mutation = name in MUTATION_OPS

        def _make(op_name: str, original_fn: Any, is_mut: bool):
            def w(**kw):
                friendly = _OP_NAMES.get(op_name, op_name)
                kw_summary = {k: str(v)[:60] for k, v in kw.items()}
                _log(on_event, "tool", f"→ {friendly}({kw_summary})")

                try:
                    result = original_fn(**kw)
                except Exception as exc:
                    import traceback
                    tb = traceback.format_exc()
                    _log(on_event, "error", f"  ✗ {friendly} 异常: {exc}\n{tb[:600]}")
                    raise

                if isinstance(result, dict) and "error" in result:
                    _log(on_event, "error", f"  ✗ {friendly}: {result['error']}")
                elif isinstance(result, str):
                    _log(on_event, "tool", f"  ✓ {friendly}: {result[:80]}")
                elif isinstance(result, list):
                    _log(on_event, "tool", f"  ✓ {friendly}: {len(result)} items")
                else:
                    _log(on_event, "tool", f"  ✓ {friendly}")

                if is_mut:
                    round_counter[0] += 1
                    node_spans: dict[str, list[int]] = {}
                    if session.tree:
                        for nid, node in session.tree.nodes.items():
                            node_spans[nid] = list(node.char_span)
                    snapshot = {
                        "type": "tree_snapshot",
                        "op": op_name,
                        "round": round_counter[0],
                        "tree_outline": session.tree.get_outline() if session.tree else [],
                        "article_text": session.article_text,
                        "node_spans": node_spans,
                    }
                    on_event(snapshot)
                    _append_snapshot(workdir, snapshot)
                return result
            return w

        wrapped[name] = _make(name, fn, is_mutation)
    return wrapped


# ── Background runner ─────────────────────────────────────────────────────────

def _run_session_thread(
    session_id: str,
    article_text: str,
    revision_request: str,
    auto_accept: bool,
    workdir: Path,
    loop: asyncio.AbstractEventLoop,
) -> None:
    """Run session in a background thread, posting events to the asyncio queue."""
    queue = _sessions[session_id]["queue"]

    def on_event(event: dict) -> None:
        asyncio.run_coroutine_threadsafe(queue.put(event), loop)

    try:
        model = os.environ.get("MODEL_ID", "claude-3-5-sonnet-20241022")
        base_url = os.environ.get("ANTHROPIC_BASE_URL")
        api_key = os.environ.get("ANTHROPIC_API_KEY")

        if base_url:
            # Non-native Anthropic endpoint (e.g. MiniMax, Together) — use OpenAI-compat shim
            from openai import OpenAI as _OAI
            from core.llm_compat import CompatClient
            raw_client = CompatClient(_OAI(base_url=base_url, api_key=api_key), model)
        else:
            from anthropic import Anthropic
            raw_client = Anthropic(api_key=api_key)

        # Wrap client to log every LLM call
        client = _LoggingClient(raw_client, on_event, model)

        _log(on_event, "info", f"会话启动 | 模型: {model} | 自动接受: {auto_accept}")
        _log(on_event, "info", f"文章: {len(article_text)} 字符 | 需求: {revision_request[:80]}")

        from core.gate import Gate
        from core.state_machine import State, StateMachine
        import prompts.lead as _lead
        from core.agent import agent_loop
        from core.phase_configs import PHASE_CONFIGS

        session = Session(article_text=article_text, workdir=workdir)
        gate = Gate(auto_accept=auto_accept)
        sm = StateMachine()
        task_manager = TaskManager(workdir / ".tasks")

        round_counter = [0]
        started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        raw_handlers = make_all_handlers(session, task_manager, client, model)
        all_handlers = _wrap_handlers(raw_handlers, session, on_event, round_counter, workdir)

        _LEAD_TOOLS = [
            {
                "name": "transition",
                "description": "Spawn a sub-agent for the given phase. Returns the sub-agent's summary string.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "target_state": {"type": "string", "enum": ["PARSE", "PLAN", "LOCALIZE", "EXECUTE"]},
                        "task_id": {"type": "string"},
                        "feedback": {"type": "string"},
                    },
                    "required": ["target_state"],
                },
            },
            {
                "name": "emit_request",
                "description": "Present a phase-completion summary to the human and wait for approval.",
                "input_schema": {
                    "type": "object",
                    "properties": {"phase": {"type": "string"}, "summary": {"type": "string"}},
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

        def _emit_tasks() -> None:
            tasks = [
                {
                    "task_id": t.task_id,
                    "description": t.description,
                    "status": t.status.value,
                    "ops_hint": t.ops_hint,
                    "target_nodes": t.target_nodes,
                }
                for t in task_manager.list_all()
            ]
            on_event({"type": "task_update", "tasks": tasks})
            if tasks:
                _log(on_event, "info", f"任务列表更新: {[t['task_id']+'/'+t['status'] for t in tasks]}")

        def handle_transition(target_state: str, task_id: str = "", feedback: str = "") -> str:
            state = State[target_state]
            sm.transition(state)
            on_event({"type": "phase_change", "state": target_state})
            _log(on_event, "phase", f"▶ 进入阶段: {target_state}" + (f" | task={task_id}" if task_id else ""))

            prompt, phase_tools = PHASE_CONFIGS[state]
            tool_names = {t["name"] for t in phase_tools}
            phase_handlers = {k: v for k, v in all_handlers.items() if k in tool_names}

            # Each phase gets a task-appropriate initial message so the LLM
            # doesn't confuse the revision request with its current job.
            if target_state == "PARSE":
                article_len = len(article_text)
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
                # LOCALIZE / EXECUTE
                init_content = revision_request
                if feedback:
                    init_content = f"[Lead feedback]: {feedback}\n\n[Original request]: {revision_request}"
                if task_id:
                    init_content += f"\n\n[Focus task_id]: {task_id}"

            _log(on_event, "phase", f"  子 Agent 启动 ({target_state}) | 工具: {sorted(tool_names)}")
            summary = agent_loop(
                prompt=prompt,
                tools=phase_tools,
                handlers=phase_handlers,
                messages=[{"role": "user", "content": init_content}],
                client=client,
                model=model,
            )
            _log(on_event, "phase", f"  子 Agent 完成 ({target_state}) | 摘要: {str(summary)[:120]}")
            _emit_tasks()
            return summary

        def handle_emit_request(phase: str, summary: str) -> dict:
            on_event({"type": "gate_request", "phase": phase, "summary": summary})
            _log(on_event, "gate", f"检查点 [{phase}]: {summary[:100]}")
            accepted, feedback = gate.emit_request(phase, summary)
            _log(on_event, "gate", f"检查点结果: accepted={accepted}" + (f" | feedback={feedback}" if feedback else ""))
            return {"accepted": accepted, "feedback": feedback}

        def handle_task_list(**_) -> list:
            return [
                {
                    "task_id": t.task_id, "description": t.description,
                    "status": t.status.value, "ops_hint": t.ops_hint,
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

        # Wrap lead handlers too
        raw_lead_handlers = {
            "transition":   lambda **kw: handle_transition(**kw),
            "emit_request": lambda **kw: handle_emit_request(**kw),
            "task_list":    handle_task_list,
            "task_update":  lambda **kw: handle_task_update(**kw),
        }

        lead_handlers = _wrap_handlers(raw_lead_handlers, session, on_event, [0], workdir)
        # transition/emit_request are special — use originals (already logged inside)
        lead_handlers["transition"]   = lambda **kw: handle_transition(**kw)
        lead_handlers["emit_request"] = lambda **kw: handle_emit_request(**kw)

        _log(on_event, "info", "Lead Agent 启动，开始全流程…")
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

        _log(on_event, "info", "✓ 全流程完成")
        on_event({"type": "done", "article_text": session.article_text})
        _write_session_meta(workdir, session_id, started_at, article_text,
                            revision_request, round_counter[0], "done")

    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        _log(on_event, "error", f"错误: {exc}\n{tb[:500]}")
        on_event({"type": "error", "message": str(exc)})
        try:
            _write_session_meta(workdir, session_id, started_at, article_text,
                                revision_request, round_counter[0], "error")
        except Exception:
            pass
    finally:
        asyncio.run_coroutine_threadsafe(queue.put(None), loop)
        _sessions[session_id]["done"] = True


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


class StartRequest(BaseModel):
    article_text: str
    revision_request: str
    auto_accept: bool = True


@app.post("/session/start")
async def start_session(req: StartRequest):
    session_id = str(uuid.uuid4())
    loop = asyncio.get_event_loop()
    queue: asyncio.Queue = asyncio.Queue()
    _sessions[session_id] = {"queue": queue, "done": False}

    workdir = _ROOT / ".web_sessions" / session_id
    workdir.mkdir(parents=True, exist_ok=True)

    thread = threading.Thread(
        target=_run_session_thread,
        args=(session_id, req.article_text, req.revision_request, req.auto_accept, workdir, loop),
        daemon=True,
    )
    thread.start()

    return JSONResponse({"session_id": session_id})


@app.get("/session/{session_id}/events")
async def session_events(session_id: str):
    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    queue = _sessions[session_id]["queue"]

    async def event_generator():
        while True:
            event = await queue.get()
            if event is None:
                break
            yield {"data": json.dumps(event, ensure_ascii=False)}

    return EventSourceResponse(event_generator())


class GateResponse(BaseModel):
    accepted: bool
    feedback: str = ""


@app.post("/session/{session_id}/gate")
async def gate_response(session_id: str, resp: GateResponse):
    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    _sessions[session_id]["gate_response"] = {"accepted": resp.accepted, "feedback": resp.feedback}
    return {"ok": True}


# ── Session history endpoints ─────────────────────────────────────────────────

@app.get("/sessions")
async def list_sessions():
    """Return a list of all past sessions (sorted newest-first)."""
    sessions_root = _ROOT / ".web_sessions"
    results = []
    if sessions_root.exists():
        for meta_path in sessions_root.glob("*/session_meta.json"):
            try:
                with open(meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
                results.append(meta)
            except Exception:
                pass
    results.sort(key=lambda m: m.get("started_at", ""), reverse=True)
    return JSONResponse(results)


@app.get("/session/{session_id}/snapshots")
async def get_session_snapshots(session_id: str):
    """Return all tree_snapshots for a completed session as a JSON array."""
    snap_path = _ROOT / ".web_sessions" / session_id / "snapshots.jsonl"
    if not snap_path.exists():
        raise HTTPException(status_code=404, detail="Snapshots not found")
    snapshots = []
    with open(snap_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    snapshots.append(json.loads(line))
                except Exception:
                    pass
    return JSONResponse(snapshots)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web.server:app", host="0.0.0.0", port=8000, reload=True)
