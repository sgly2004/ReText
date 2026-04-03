from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from models.edit_task import EditTask, EditStatus


TOOLS = [
    {
        "name": "task_create",
        "description": (
            "Create a new EditTask for a unit of modification. "
            "Use one task per coherent change (e.g. 'shorten the introduction'). "
            "ops_hint must be a comma-separated list from: delete, insert, move, split, merge."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "description": {"type": "string", "description": "What needs to change, in plain language"},
                "granularity": {"type": "string", "description": "The modification level: paragraph, sentence, section, etc."},
                "ops_hint": {"type": "string", "description": "Likely atomic operations, e.g. 'delete' or 'split, insert'"},
                "target_nodes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional: node_ids if already known from outline",
                },
            },
            "required": ["description", "granularity", "ops_hint"],
        },
    },
    {
        "name": "task_update",
        "description": "Update an EditTask's status, target_nodes, or commit_hash.",
        "input_schema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"},
                "status": {
                    "type": "string",
                    "enum": ["pending", "localized", "in_progress", "done", "failed"],
                },
                "target_nodes": {"type": "array", "items": {"type": "string"}},
                "commit_hash": {"type": "string"},
            },
            "required": ["task_id"],
        },
    },
    {
        "name": "task_list",
        "description": "List all EditTasks with their current status.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "task_get",
        "description": "Get full details of a single EditTask by task_id.",
        "input_schema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"},
            },
            "required": ["task_id"],
        },
    },
]


class TaskManager:
    def __init__(self, tasks_dir: Path) -> None:
        self.tasks_dir = tasks_dir
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        self._create_seq = 0

    def create(
        self,
        description: str,
        granularity: str,
        ops_hint: str,
        target_nodes: list[str] | None = None,
        blocked_by: list[str] | None = None,
    ) -> EditTask:
        self._create_seq += 1
        task_id = (
            f"t_{int(time.time() * 1000):013d}_{self._create_seq:04d}_{uuid.uuid4().hex[:4]}"
        )
        task = EditTask(
            task_id=task_id,
            description=description,
            granularity=granularity,
            ops_hint=ops_hint,
            target_nodes=target_nodes or [],
            blocked_by=blocked_by or [],
        )
        self._save(task)
        return task

    def get(self, task_id: str) -> EditTask | None:
        path = self.tasks_dir / f"{task_id}.json"
        if not path.exists():
            return None
        return self._load(path)

    def update(
        self,
        task_id: str,
        status: str | None = None,
        target_nodes: list[str] | None = None,
        commit_hash: str | None = None,
    ) -> EditTask | None:
        task = self.get(task_id)
        if task is None:
            return None
        if status is not None:
            task.status = EditStatus(status)
        if target_nodes is not None:
            task.target_nodes = target_nodes
        if commit_hash is not None:
            task.commit_hash = commit_hash
        self._save(task)
        return task

    def list_all(self) -> list[EditTask]:
        return [self._load(p) for p in sorted(self.tasks_dir.glob("t_*.json"))]

    def _save(self, task: EditTask) -> None:
        path = self.tasks_dir / f"{task.task_id}.json"
        data = {
            "task_id": task.task_id,
            "description": task.description,
            "granularity": task.granularity,
            "ops_hint": task.ops_hint,
            "status": task.status.value,
            "target_nodes": task.target_nodes,
            "commit_hash": task.commit_hash,
            "blocked_by": task.blocked_by,
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2))

    def _load(self, path: Path) -> EditTask:
        data = json.loads(path.read_text())
        return EditTask(
            task_id=data["task_id"],
            description=data["description"],
            granularity=data["granularity"],
            ops_hint=data["ops_hint"],
            status=EditStatus(data["status"]),
            target_nodes=data.get("target_nodes", []),
            commit_hash=data.get("commit_hash"),
            blocked_by=data.get("blocked_by", []),
        )


def make_handlers(task_manager: TaskManager) -> dict:
    def _task_to_dict(task: EditTask) -> dict:
        return {
            "task_id": task.task_id,
            "description": task.description,
            "granularity": task.granularity,
            "ops_hint": task.ops_hint,
            "status": task.status.value,
            "target_nodes": task.target_nodes,
            "commit_hash": task.commit_hash,
            "blocked_by": task.blocked_by,
        }

    def handle_create(**kw) -> dict:
        task = task_manager.create(
            description=kw["description"],
            granularity=kw["granularity"],
            ops_hint=kw["ops_hint"],
            target_nodes=kw.get("target_nodes"),
        )
        return _task_to_dict(task)

    def handle_update(**kw) -> dict:
        task = task_manager.update(
            task_id=kw["task_id"],
            status=kw.get("status"),
            target_nodes=kw.get("target_nodes"),
            commit_hash=kw.get("commit_hash"),
        )
        if task is None:
            return {"error": f"Task '{kw['task_id']}' not found."}
        return _task_to_dict(task)

    def handle_list(**_) -> list:
        return [_task_to_dict(t) for t in task_manager.list_all()]

    def handle_get(**kw) -> dict:
        task = task_manager.get(kw["task_id"])
        if task is None:
            return {"error": f"Task '{kw['task_id']}' not found."}
        return _task_to_dict(task)

    return {
        "task_create": handle_create,
        "task_update": handle_update,
        "task_list": handle_list,
        "task_get": handle_get,
    }
