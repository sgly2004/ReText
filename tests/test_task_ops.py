import json

import pytest

from models.edit_task import EditStatus
from tools.task_ops import TaskManager, make_handlers, TOOLS


@pytest.fixture
def tmp_tasks(tmp_path):
    return TaskManager(tmp_path / ".tasks")


def test_task_create_returns_task(tmp_tasks):
    task = tmp_tasks.create("Shorten intro", "paragraph", "delete")
    assert task.task_id.startswith("t_")
    assert task.description == "Shorten intro"
    assert task.granularity == "paragraph"
    assert task.ops_hint == "delete"
    assert task.status == EditStatus.PENDING


def test_task_create_persists_to_file(tmp_tasks):
    task = tmp_tasks.create("Test task", "sentence", "split")
    task_file = tmp_tasks.tasks_dir / f"{task.task_id}.json"
    assert task_file.exists()
    data = json.loads(task_file.read_text())
    assert data["task_id"] == task.task_id
    assert data["status"] == "pending"


def test_task_get_existing(tmp_tasks):
    task = tmp_tasks.create("Test", "paragraph", "delete")
    retrieved = tmp_tasks.get(task.task_id)
    assert retrieved is not None
    assert retrieved.task_id == task.task_id
    assert retrieved.description == "Test"


def test_task_get_nonexistent(tmp_tasks):
    assert tmp_tasks.get("t_nonexistent") is None


def test_task_update_status(tmp_tasks):
    task = tmp_tasks.create("Test", "paragraph", "delete")
    updated = tmp_tasks.update(task.task_id, status="localized")
    assert updated.status == EditStatus.LOCALIZED
    retrieved = tmp_tasks.get(task.task_id)
    assert retrieved.status == EditStatus.LOCALIZED


def test_task_update_target_nodes(tmp_tasks):
    task = tmp_tasks.create("Test", "paragraph", "delete")
    updated = tmp_tasks.update(task.task_id, target_nodes=["n_001", "n_002"])
    assert updated.target_nodes == ["n_001", "n_002"]


def test_task_update_commit_hash(tmp_tasks):
    task = tmp_tasks.create("Test", "paragraph", "delete")
    updated = tmp_tasks.update(task.task_id, commit_hash="abc123def")
    assert updated.commit_hash == "abc123def"


def test_task_list_all_empty(tmp_tasks):
    assert tmp_tasks.list_all() == []


def test_task_list_all_multiple(tmp_tasks):
    tmp_tasks.create("Task A", "paragraph", "delete")
    tmp_tasks.create("Task B", "sentence", "split")
    tmp_tasks.create("Task C", "section", "merge")
    tasks = tmp_tasks.list_all()
    assert len(tasks) == 3


def test_task_list_all_preserves_order(tmp_tasks):
    t1 = tmp_tasks.create("First", "paragraph", "delete")
    t2 = tmp_tasks.create("Second", "sentence", "insert")
    tasks = tmp_tasks.list_all()
    ids = [t.task_id for t in tasks]
    assert ids.index(t1.task_id) < ids.index(t2.task_id)


# --- Handler interface ---


def test_handlers_tool_names():
    names = {t["name"] for t in TOOLS}
    assert names == {"task_create", "task_update", "task_list", "task_get"}


def test_handlers_task_create(tmp_path):
    mgr = TaskManager(tmp_path / ".tasks")
    handlers = make_handlers(mgr)
    result = handlers["task_create"](
        description="Insert conclusion",
        granularity="section",
        ops_hint="insert",
    )
    assert "task_id" in result
    assert result["status"] == "pending"


def test_handlers_task_list(tmp_path):
    mgr = TaskManager(tmp_path / ".tasks")
    mgr.create("A", "paragraph", "delete")
    handlers = make_handlers(mgr)
    result = handlers["task_list"]()
    assert isinstance(result, list)
    assert len(result) == 1


def test_handlers_task_get(tmp_path):
    mgr = TaskManager(tmp_path / ".tasks")
    task = mgr.create("B", "sentence", "split")
    handlers = make_handlers(mgr)
    result = handlers["task_get"](task_id=task.task_id)
    assert result["description"] == "B"


def test_handlers_task_get_not_found(tmp_path):
    mgr = TaskManager(tmp_path / ".tasks")
    handlers = make_handlers(mgr)
    result = handlers["task_get"](task_id="t_missing")
    assert "error" in result
