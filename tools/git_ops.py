from __future__ import annotations

import subprocess
from pathlib import Path

from core.session import Session


TOOLS = [
    {
        "name": "git_commit",
        "description": (
            "Stage all changes and commit with message '[task_id] description'. "
            "Returns commit_hash on success. Call after applying atomic operations."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "The EditTask ID, e.g. 't_abc123'"},
                "description": {"type": "string", "description": "Short commit description"},
            },
            "required": ["task_id", "description"],
        },
    },
    {
        "name": "git_revert",
        "description": (
            "Revert the commit associated with a task_id using 'git revert --no-edit'. "
            "Searches git log for '[task_id]' in commit messages."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "The EditTask ID to revert"},
            },
            "required": ["task_id"],
        },
    },
    {
        "name": "git_log",
        "description": "Return the last 20 git commits as one-line summaries.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
]


def _run(workdir: Path, *args: str) -> tuple[int, str]:
    result = subprocess.run(
        ["git", *args],
        cwd=workdir,
        capture_output=True,
        text=True,
    )
    output = (result.stdout + result.stderr).strip()
    return result.returncode, output


def make_handlers(session: Session) -> dict:
    return {
        "git_commit": lambda **kw: _handle_commit(session, kw["task_id"], kw["description"]),
        "git_revert": lambda **kw: _handle_revert(session, kw["task_id"]),
        "git_log": lambda **_: _handle_log(session),
    }


def _handle_commit(session: Session, task_id: str, description: str) -> dict:
    workdir = session.workdir
    _run(workdir, "add", "-A")
    msg = f"[{task_id}] {description}"
    code, out = _run(workdir, "commit", "-m", msg)
    if code != 0:
        if "nothing to commit" in out.lower():
            return {"error": "nothing to commit", "message": out}
        return {"error": out}
    _, sha = _run(workdir, "rev-parse", "HEAD")
    return {"commit_hash": sha, "message": out}


def _handle_revert(session: Session, task_id: str) -> dict:
    workdir = session.workdir
    _, log = _run(workdir, "log", "--oneline", "-100")
    for line in log.splitlines():
        if f"[{task_id}]" in line:
            commit_hash = line.split()[0]
            code, out = _run(workdir, "revert", "--no-edit", "-X", "theirs", commit_hash)
            if code != 0:
                return {"error": out}
            return {"reverted": commit_hash, "result": out}
    return {"error": f"No commit found for task_id '{task_id}' in last 100 commits."}


def _handle_log(session: Session) -> str:
    _, log = _run(session.workdir, "log", "--oneline", "-20")
    return log
