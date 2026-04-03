# Dendrite-v2 Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a complete agent-based document modification system that parses articles into a DocumentTree, localizes modifications precisely, applies atomic operations, and commits each task independently.

**Architecture:** Single `agent_loop` function configured by prompts+tools per phase; Lead Agent orchestrates via state machine; Session holds in-memory state (article_text + tree); EditTask persisted to `.tasks/*.json`; `tree_expand.py` makes nested LLM calls; all other tools are pure data operations.

**Tech Stack:** Python 3.11+, anthropic SDK, python-dotenv, pytest

---

## Task 1: Project scaffold — requirements.txt, package structure, conftest

**Files:**
- Create: `requirements.txt`
- Create: `models/__init__.py`
- Create: `tools/__init__.py`
- Create: `core/__init__.py`
- Create: `prompts/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_scaffold.py
import importlib

def test_models_importable():
    importlib.import_module("models")

def test_tools_importable():
    importlib.import_module("tools")

def test_core_importable():
    importlib.import_module("core")

def test_prompts_importable():
    importlib.import_module("prompts")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd Dendrite-v2 && pytest tests/test_scaffold.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Create all package files**

`requirements.txt`:
```
anthropic>=0.45.0
python-dotenv>=1.0.0
pytest>=8.0.0
```

`tests/conftest.py`:
```python
import sys
from pathlib import Path

# Make project root importable
sys.path.insert(0, str(Path(__file__).parent.parent))
```

`models/__init__.py`, `tools/__init__.py`, `core/__init__.py`, `prompts/__init__.py`, `tests/__init__.py`: all empty files.

- [ ] **Step 4: Run test to verify it passes**

Run: `pip install -r requirements.txt && pytest tests/test_scaffold.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add requirements.txt models/__init__.py tools/__init__.py core/__init__.py prompts/__init__.py tests/__init__.py tests/conftest.py tests/test_scaffold.py
git commit -m "chore: scaffold project structure and packages"
```

---

## Task 2: models/ — DocumentNode, DocumentTree, EditTask dataclasses

**Files:**
- Create: `models/document_node.py`
- Create: `models/document_tree.py`
- Create: `models/edit_task.py`
- Create: `tests/test_models.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_models.py
import json
import pytest
from models.document_node import DocumentNode
from models.document_tree import DocumentTree
from models.edit_task import EditTask, EditStatus


def _make_node(node_id, level, description, content=None,
               char_span=(0, 10), parent_id=None, children_ids=None):
    return DocumentNode(
        node_id=node_id, level=level, description=description,
        content=content, char_span=char_span, parent_id=parent_id,
        children_ids=children_ids or [],
    )


def _make_tree():
    root = _make_node("n_root", "article", "Root desc",
                      char_span=(0, 50), children_ids=["n_001", "n_002"])
    c1 = _make_node("n_001", "paragraph", "Para 1",
                    content="Hello world.", char_span=(0, 12), parent_id="n_root")
    c2 = _make_node("n_002", "paragraph", "Para 2",
                    content="Goodbye world.", char_span=(12, 26), parent_id="n_root")
    return DocumentTree(root_id="n_root",
                        nodes={"n_root": root, "n_001": c1, "n_002": c2})


# --- DocumentNode ---

def test_document_node_defaults():
    node = _make_node("n_001", "paragraph", "Test", content="Hello", char_span=(0, 5))
    assert node.is_expanded is False
    assert node.children_ids == []
    assert node.parent_id is None


def test_document_node_all_fields():
    node = DocumentNode(
        node_id="n_abc", level="section", description="A section",
        content=None, char_span=(0, 100),
        parent_id="n_root", children_ids=["n_001", "n_002"], is_expanded=True,
    )
    assert node.node_id == "n_abc"
    assert node.level == "section"
    assert node.content is None
    assert node.is_expanded is True
    assert node.children_ids == ["n_001", "n_002"]


# --- DocumentTree ---

def test_tree_get_node_found():
    tree = _make_tree()
    node = tree.get_node("n_001")
    assert node is not None
    assert node.level == "paragraph"


def test_tree_get_node_not_found():
    tree = _make_tree()
    assert tree.get_node("nonexistent") is None


def test_tree_get_outline_structure():
    tree = _make_tree()
    outline = tree.get_outline()
    assert len(outline) == 3
    root_entry = outline[0]
    assert root_entry["node_id"] == "n_root"
    assert root_entry["depth"] == 0
    assert outline[1]["depth"] == 1
    assert outline[2]["depth"] == 1


def test_tree_get_outline_no_content():
    tree = _make_tree()
    outline = tree.get_outline()
    for entry in outline:
        assert "content" not in entry


def test_tree_get_outline_fields():
    tree = _make_tree()
    outline = tree.get_outline()
    entry = outline[0]
    assert "node_id" in entry
    assert "level" in entry
    assert "description" in entry
    assert "depth" in entry
    assert "has_content" in entry
    assert "is_expanded" in entry
    assert "children_count" in entry


def test_tree_json_roundtrip():
    tree = _make_tree()
    restored = DocumentTree.from_json(tree.to_json())
    assert restored.root_id == "n_root"
    assert set(restored.nodes.keys()) == {"n_root", "n_001", "n_002"}
    n1 = restored.get_node("n_001")
    assert n1.content == "Hello world."
    assert n1.char_span == (0, 12)
    assert n1.parent_id == "n_root"
    assert n1.is_expanded is False


def test_tree_json_roundtrip_none_content():
    tree = _make_tree()
    restored = DocumentTree.from_json(tree.to_json())
    root = restored.get_node("n_root")
    assert root.content is None
    assert root.children_ids == ["n_001", "n_002"]


# --- EditTask ---

def test_edit_task_defaults():
    task = EditTask(task_id="t_001", description="Shorten intro",
                    granularity="paragraph", ops_hint="delete")
    assert task.status == EditStatus.PENDING
    assert task.target_nodes == []
    assert task.commit_hash is None
    assert task.blocked_by == []


def test_edit_status_values():
    assert EditStatus.PENDING.value == "pending"
    assert EditStatus.LOCALIZED.value == "localized"
    assert EditStatus.IN_PROGRESS.value == "in_progress"
    assert EditStatus.DONE.value == "done"
    assert EditStatus.FAILED.value == "failed"


def test_edit_task_with_all_fields():
    task = EditTask(
        task_id="t_001", description="Merge two paras",
        granularity="paragraph", ops_hint="merge",
        status=EditStatus.DONE,
        target_nodes=["n_001", "n_002"],
        commit_hash="abc123",
        blocked_by=["t_000"],
    )
    assert task.status == EditStatus.DONE
    assert task.target_nodes == ["n_001", "n_002"]
    assert task.commit_hash == "abc123"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'models.document_node'`

- [ ] **Step 3: Implement the dataclasses**

`models/document_node.py`:
```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DocumentNode:
    node_id: str
    level: str
    description: str
    content: Optional[str]
    char_span: tuple[int, int]
    parent_id: Optional[str]
    children_ids: list[str] = field(default_factory=list)
    is_expanded: bool = False
```

`models/document_tree.py`:
```python
from __future__ import annotations
import json
from dataclasses import dataclass
from typing import Optional

from models.document_node import DocumentNode


@dataclass
class DocumentTree:
    root_id: str
    nodes: dict[str, DocumentNode]

    def get_node(self, node_id: str) -> Optional[DocumentNode]:
        return self.nodes.get(node_id)

    def get_outline(self) -> list[dict]:
        result = []

        def walk(node_id: str, depth: int) -> None:
            node = self.nodes[node_id]
            result.append({
                "node_id": node.node_id,
                "level": node.level,
                "description": node.description,
                "depth": depth,
                "has_content": node.content is not None,
                "is_expanded": node.is_expanded,
                "children_count": len(node.children_ids),
            })
            for child_id in node.children_ids:
                walk(child_id, depth + 1)

        walk(self.root_id, 0)
        return result

    def to_json(self) -> str:
        data = {
            "root_id": self.root_id,
            "nodes": {
                k: {
                    "node_id": v.node_id,
                    "level": v.level,
                    "description": v.description,
                    "content": v.content,
                    "char_span": list(v.char_span),
                    "parent_id": v.parent_id,
                    "children_ids": v.children_ids,
                    "is_expanded": v.is_expanded,
                }
                for k, v in self.nodes.items()
            },
        }
        return json.dumps(data, ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, s: str) -> DocumentTree:
        data = json.loads(s)
        nodes: dict[str, DocumentNode] = {}
        for k, v in data["nodes"].items():
            nodes[k] = DocumentNode(
                node_id=v["node_id"],
                level=v["level"],
                description=v["description"],
                content=v["content"],
                char_span=tuple(v["char_span"]),
                parent_id=v["parent_id"],
                children_ids=v["children_ids"],
                is_expanded=v.get("is_expanded", False),
            )
        return cls(root_id=data["root_id"], nodes=nodes)
```

`models/edit_task.py`:
```python
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class EditStatus(Enum):
    PENDING = "pending"
    LOCALIZED = "localized"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    FAILED = "failed"


@dataclass
class EditTask:
    task_id: str
    description: str
    granularity: str
    ops_hint: str
    status: EditStatus = EditStatus.PENDING
    target_nodes: list[str] = field(default_factory=list)
    commit_hash: Optional[str] = None
    blocked_by: list[str] = field(default_factory=list)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_models.py -v`
Expected: PASS (17 tests)

- [ ] **Step 5: Commit**

```bash
git add models/document_node.py models/document_tree.py models/edit_task.py tests/test_models.py
git commit -m "feat: add DocumentNode, DocumentTree, EditTask dataclasses"
```

---

## Task 3: tools/tree_read.py — 渐进加载只读工具

**Files:**
- Create: `tools/tree_read.py`
- Create: `tests/test_tree_read.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_tree_read.py
import pytest
from models.document_node import DocumentNode
from models.document_tree import DocumentTree
from core.session import Session
from tools.tree_read import make_handlers, TOOLS


def _make_session():
    article = "Hello world. Goodbye world."
    root = DocumentNode(
        node_id="n_root", level="article", description="Root",
        content=None, char_span=(0, 27),
        parent_id=None, children_ids=["n_001", "n_002"],
    )
    c1 = DocumentNode(
        node_id="n_001", level="paragraph", description="Para 1",
        content="Hello world.", char_span=(0, 12), parent_id="n_root",
    )
    c2 = DocumentNode(
        node_id="n_002", level="paragraph", description="Para 2",
        content=" Goodbye world.", char_span=(12, 27), parent_id="n_root",
    )
    tree = DocumentTree(root_id="n_root", nodes={"n_root": root, "n_001": c1, "n_002": c2})
    from pathlib import Path
    return Session(article_text=article, workdir=Path("."), tree=tree)


def test_tools_schema_names():
    names = {t["name"] for t in TOOLS}
    assert names == {"get_tree_outline", "get_node_meta", "get_node_content"}


def test_tools_have_required_fields():
    for tool in TOOLS:
        assert "name" in tool
        assert "description" in tool
        assert "input_schema" in tool


def test_get_tree_outline_returns_list():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["get_tree_outline"]()
    assert isinstance(result, list)
    assert len(result) == 3


def test_get_tree_outline_no_content_field():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["get_tree_outline"]()
    for entry in result:
        assert "content" not in entry


def test_get_tree_outline_depths():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["get_tree_outline"]()
    assert result[0]["depth"] == 0
    assert result[1]["depth"] == 1
    assert result[2]["depth"] == 1


def test_get_node_meta_parent_and_siblings():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["get_node_meta"](node_id="n_001")
    assert result["node_id"] == "n_001"
    assert result["parent"]["node_id"] == "n_root"
    assert len(result["siblings"]) == 1
    assert result["siblings"][0]["node_id"] == "n_002"


def test_get_node_meta_children():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["get_node_meta"](node_id="n_root")
    assert len(result["children"]) == 2
    assert result["parent"] is None
    assert result["siblings"] == []


def test_get_node_meta_not_found():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["get_node_meta"](node_id="n_999")
    assert "error" in result


def test_get_node_content_leaf():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["get_node_content"](node_id="n_001")
    assert result["content"] == "Hello world."
    assert result["char_span"] == [0, 12]


def test_get_node_content_non_leaf_error():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["get_node_content"](node_id="n_root")
    assert "error" in result


def test_get_node_content_not_found():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["get_node_content"](node_id="n_999")
    assert "error" in result


def test_no_tree_returns_error():
    from pathlib import Path
    session = Session(article_text="test", workdir=Path("."), tree=None)
    handlers = make_handlers(session)
    result = handlers["get_tree_outline"]()
    assert "error" in result
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tree_read.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tools.tree_read'`

- [ ] **Step 3: Implement tree_read.py**

First implement `core/session.py` (needed by tests):
```python
# core/session.py
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from models.document_tree import DocumentTree


@dataclass
class Session:
    article_text: str
    workdir: Path
    tree: Optional[DocumentTree] = None
```

Then `tools/tree_read.py`:
```python
from __future__ import annotations
from core.session import Session

TOOLS = [
    {
        "name": "get_tree_outline",
        "description": (
            "Get the full document tree outline (node_id, level, description, depth, "
            "has_content, is_expanded, children_count). Does NOT return node content. "
            "Call this first to understand the document structure before navigating."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_node_meta",
        "description": (
            "Get metadata for a specific node: its level, char_span, parent, "
            "children, and siblings (with descriptions). Use to navigate the tree "
            "after get_tree_outline."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string", "description": "The node ID to inspect"},
            },
            "required": ["node_id"],
        },
    },
    {
        "name": "get_node_content",
        "description": (
            "Get the full verbatim text content of a LEAF node. "
            "Returns an error for non-leaf nodes — expand them first. "
            "Only call when you need the actual text for reading or modification."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string", "description": "The leaf node ID"},
            },
            "required": ["node_id"],
        },
    },
]


def make_handlers(session: Session) -> dict:
    return {
        "get_tree_outline": lambda **_: _handle_outline(session),
        "get_node_meta": lambda **kw: _handle_meta(session, kw["node_id"]),
        "get_node_content": lambda **kw: _handle_content(session, kw["node_id"]),
    }


def _handle_outline(session: Session) -> list | dict:
    if session.tree is None:
        return {"error": "No document tree loaded. Call parse_from_text first."}
    return session.tree.get_outline()


def _handle_meta(session: Session, node_id: str) -> dict:
    if session.tree is None:
        return {"error": "No document tree loaded."}
    node = session.tree.get_node(node_id)
    if node is None:
        return {"error": f"Node '{node_id}' not found in tree."}

    parent = session.tree.get_node(node.parent_id) if node.parent_id else None
    siblings = []
    if parent:
        siblings = [
            {"node_id": sid, "description": session.tree.get_node(sid).description}
            for sid in parent.children_ids
            if sid != node_id
        ]
    children = [
        {"node_id": cid, "description": session.tree.get_node(cid).description}
        for cid in node.children_ids
    ]
    return {
        "node_id": node_id,
        "level": node.level,
        "char_span": list(node.char_span),
        "is_expanded": node.is_expanded,
        "parent": {"node_id": parent.node_id, "description": parent.description}
                  if parent else None,
        "children": children,
        "siblings": siblings,
    }


def _handle_content(session: Session, node_id: str) -> dict:
    if session.tree is None:
        return {"error": "No document tree loaded."}
    node = session.tree.get_node(node_id)
    if node is None:
        return {"error": f"Node '{node_id}' not found in tree."}
    if node.children_ids:
        return {
            "error": (
                f"Node '{node_id}' is not a leaf (has {len(node.children_ids)} children). "
                "Call get_node_meta to see children, or expand further."
            )
        }
    start, end = node.char_span
    content = node.content if node.content is not None else session.article_text[start:end]
    return {"node_id": node_id, "content": content, "char_span": [start, end]}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_tree_read.py -v`
Expected: PASS (13 tests)

- [ ] **Step 5: Commit**

```bash
git add core/session.py tools/tree_read.py tests/test_tree_read.py
git commit -m "feat: add Session dataclass and tree_read tools (progressive loading)"
```

---

## Task 4: core/state_machine.py + core/gate.py

**Files:**
- Create: `core/state_machine.py`
- Create: `core/gate.py`
- Create: `tests/test_core.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_core.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_core.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.state_machine'`

- [ ] **Step 3: Implement state_machine.py and gate.py**

`core/state_machine.py`:
```python
from __future__ import annotations
from enum import Enum, auto


class State(Enum):
    IDLE = auto()
    PARSE = auto()
    PLAN = auto()
    LOCALIZE = auto()
    EXECUTE = auto()


VALID_TRANSITIONS: dict[State, set[State]] = {
    State.IDLE:     {State.PARSE},
    State.PARSE:    {State.PLAN, State.IDLE},
    State.PLAN:     {State.LOCALIZE, State.IDLE},
    State.LOCALIZE: {State.EXECUTE, State.PLAN},
    State.EXECUTE:  {State.LOCALIZE, State.IDLE},
}


class InvalidTransitionError(Exception):
    pass


class StateMachine:
    def __init__(self) -> None:
        self.state = State.IDLE

    def transition(self, target: State) -> None:
        allowed = VALID_TRANSITIONS.get(self.state, set())
        if target not in allowed:
            raise InvalidTransitionError(
                f"Cannot transition from {self.state.name} to {target.name}. "
                f"Allowed: {[s.name for s in allowed]}"
            )
        self.state = target
```

`core/gate.py`:
```python
from __future__ import annotations


class Gate:
    def __init__(self, auto_accept: bool = True) -> None:
        self.auto_accept = auto_accept

    def emit_request(self, phase: str, summary: str) -> tuple[bool, str]:
        """
        Emit a phase-completion request to the human.

        Returns (accepted: bool, feedback: str).
        In auto_accept mode, always returns (True, "").
        In manual mode, blocks on stdin:
          - "accept"          → (True, "")
          - "reject: <text>"  → (False, "<text>")
          - anything else     → treated as accept
        """
        if self.auto_accept:
            return True, ""

        print(f"\n{'='*60}")
        print(f"[Gate] Phase: {phase}")
        print(f"[Gate] Summary:\n{summary}")
        print(f"{'='*60}")
        print("Type 'accept' to proceed, or 'reject: <your feedback>' to retry.")
        response = input("> ").strip()

        if response.lower().startswith("reject:"):
            feedback = response[len("reject:"):].strip()
            return False, feedback
        return True, ""
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_core.py -v`
Expected: PASS (18 tests)

- [ ] **Step 5: Commit**

```bash
git add core/state_machine.py core/gate.py tests/test_core.py
git commit -m "feat: add StateMachine (State enum + transitions) and Gate (request-response)"
```

---

## Task 5: tools/task_ops.py — EditTask CRUD + 文件持久化

**Files:**
- Create: `tools/task_ops.py`
- Create: `tests/test_task_ops.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_task_ops.py
import json
import pytest
from pathlib import Path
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
    # Verify persisted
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_task_ops.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tools.task_ops'`

- [ ] **Step 3: Implement task_ops.py**

```python
# tools/task_ops.py
from __future__ import annotations
import json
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
                    "type": "array", "items": {"type": "string"},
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

    def create(
        self,
        description: str,
        granularity: str,
        ops_hint: str,
        target_nodes: list[str] | None = None,
        blocked_by: list[str] | None = None,
    ) -> EditTask:
        task_id = f"t_{uuid.uuid4().hex[:6]}"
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_task_ops.py -v`
Expected: PASS (17 tests)

- [ ] **Step 5: Commit**

```bash
git add tools/task_ops.py tests/test_task_ops.py
git commit -m "feat: add TaskManager and task_ops tools (CRUD + file persistence)"
```

---

## Task 6: tools/git_ops.py — git commit / revert / log

**Files:**
- Create: `tools/git_ops.py`
- Create: `tests/test_git_ops.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_git_ops.py
import subprocess
import pytest
from pathlib import Path
from tools.git_ops import make_handlers, TOOLS


@pytest.fixture
def git_repo(tmp_path):
    """Create a real temp git repo."""
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"],
                   cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"],
                   cwd=tmp_path, check=True, capture_output=True)
    # Initial commit so HEAD exists
    (tmp_path / "article.txt").write_text("Initial text.\n")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)
    return tmp_path


def test_tools_schema_names():
    names = {t["name"] for t in TOOLS}
    assert names == {"git_commit", "git_revert", "git_log"}


def test_git_commit_creates_commit(git_repo):
    from core.session import Session
    session = Session(article_text="", workdir=git_repo)
    handlers = make_handlers(session)

    (git_repo / "article.txt").write_text("Modified text.\n")
    result = handlers["git_commit"](task_id="t_abc123", description="shorten intro")

    assert "commit_hash" in result
    assert len(result["commit_hash"]) == 40  # full SHA

    # Verify commit message contains task_id
    log = subprocess.run(["git", "log", "--oneline", "-1"],
                         cwd=git_repo, capture_output=True, text=True).stdout
    assert "[t_abc123]" in log


def test_git_commit_no_changes_returns_error(git_repo):
    from core.session import Session
    session = Session(article_text="", workdir=git_repo)
    handlers = make_handlers(session)
    result = handlers["git_commit"](task_id="t_001", description="nothing changed")
    assert "error" in result or "nothing" in result.get("message", "").lower()


def test_git_log_returns_string(git_repo):
    from core.session import Session
    session = Session(article_text="", workdir=git_repo)
    handlers = make_handlers(session)
    result = handlers["git_log"]()
    assert isinstance(result, str)
    assert "init" in result


def test_git_revert_finds_and_reverts(git_repo):
    from core.session import Session
    session = Session(article_text="", workdir=git_repo)
    handlers = make_handlers(session)

    # Make a commit for t_xyz
    (git_repo / "article.txt").write_text("Changed by t_xyz.\n")
    handlers["git_commit"](task_id="t_xyz", description="some change")

    # Make another commit so we have something to revert to
    (git_repo / "article.txt").write_text("Changed again.\n")
    handlers["git_commit"](task_id="t_zzz", description="another change")

    result = handlers["git_revert"](task_id="t_xyz")
    assert "error" not in result
    assert "reverted" in result


def test_git_revert_not_found(git_repo):
    from core.session import Session
    session = Session(article_text="", workdir=git_repo)
    handlers = make_handlers(session)
    result = handlers["git_revert"](task_id="t_missing")
    assert "error" in result
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_git_ops.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tools.git_ops'`

- [ ] **Step 3: Implement git_ops.py**

```python
# tools/git_ops.py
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
        ["git", *args], cwd=workdir,
        capture_output=True, text=True,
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
        if "nothing to commit" in out:
            return {"error": "nothing to commit", "message": out}
        return {"error": out}
    code2, sha = _run(workdir, "rev-parse", "HEAD")
    return {"commit_hash": sha, "message": out}


def _handle_revert(session: Session, task_id: str) -> dict:
    workdir = session.workdir
    _, log = _run(workdir, "log", "--oneline", "-100")
    for line in log.splitlines():
        if f"[{task_id}]" in line:
            commit_hash = line.split()[0]
            code, out = _run(workdir, "revert", "--no-edit", commit_hash)
            if code != 0:
                return {"error": out}
            return {"reverted": commit_hash, "result": out}
    return {"error": f"No commit found for task_id '{task_id}' in last 100 commits."}


def _handle_log(session: Session) -> str:
    _, log = _run(session.workdir, "log", "--oneline", "-20")
    return log
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_git_ops.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add tools/git_ops.py tests/test_git_ops.py
git commit -m "feat: add git_ops tools (commit/revert/log per task_id)"
```

---

## Task 7: tools/tree_write.py — 原子修改操作 + char_span 一致性

**Files:**
- Create: `tools/tree_write.py`
- Create: `tests/test_tree_write.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_tree_write.py
import pytest
from pathlib import Path
from models.document_node import DocumentNode
from models.document_tree import DocumentTree
from core.session import Session
from tools.tree_write import make_handlers, TOOLS


def _make_session(text=None):
    """Article: 'Hello world. Goodbye world. See you later.'
       n_root: [0, 43)  (article, no content)
         n_001: [0, 13)  'Hello world. '
         n_002: [13, 29) 'Goodbye world. '
         n_003: [29, 43) 'See you later.'
    """
    text = text or "Hello world. Goodbye world. See you later."
    root = DocumentNode("n_root", "article", "Root", None, (0, len(text)),
                        None, ["n_001", "n_002", "n_003"])
    c1 = DocumentNode("n_001", "paragraph", "Para 1",
                      "Hello world. ", (0, 13), "n_root")
    c2 = DocumentNode("n_002", "paragraph", "Para 2",
                      "Goodbye world. ", (13, 28), "n_root")
    c3 = DocumentNode("n_003", "paragraph", "Para 3",
                      "See you later.", (28, 42), "n_root")
    tree = DocumentTree("n_root", {"n_root": root, "n_001": c1, "n_002": c2, "n_003": c3})
    return Session(article_text=text, workdir=Path("."), tree=tree)


def test_tools_schema_names():
    names = {t["name"] for t in TOOLS}
    assert names == {"delete", "insert", "move", "split", "merge"}


# --- delete ---

def test_delete_removes_node_from_tree(tmp_path):
    session = _make_session()
    handlers = make_handlers(session)
    handlers["delete"](node_id="n_001")
    assert session.tree.get_node("n_001") is None


def test_delete_removes_from_parent_children(tmp_path):
    session = _make_session()
    handlers = make_handlers(session)
    handlers["delete"](node_id="n_001")
    root = session.tree.get_node("n_root")
    assert "n_001" not in root.children_ids


def test_delete_updates_article_text():
    session = _make_session()
    handlers = make_handlers(session)
    handlers["delete"](node_id="n_001")
    assert "Hello world." not in session.article_text
    assert "Goodbye world." in session.article_text


def test_delete_shifts_subsequent_spans():
    session = _make_session()
    handlers = make_handlers(session)
    deleted_len = 13  # len("Hello world. ")
    handlers["delete"](node_id="n_001")
    n002 = session.tree.get_node("n_002")
    assert n002.char_span == (0, 15)  # shifted left by 13
    n003 = session.tree.get_node("n_003")
    assert n003.char_span == (15, 29)


def test_delete_nonexistent_node_returns_error():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["delete"](node_id="n_999")
    assert "error" in result


# --- insert ---

def test_insert_adds_new_node():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["insert"](
        parent_id="n_root",
        position=1,
        content="New paragraph here. ",
        description="A new para",
    )
    assert "node_id" in result
    new_id = result["node_id"]
    assert session.tree.get_node(new_id) is not None


def test_insert_updates_parent_children():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["insert"](
        parent_id="n_root", position=1,
        content="New paragraph here. ", description="New",
    )
    root = session.tree.get_node("n_root")
    assert root.children_ids[1] == result["node_id"]


def test_insert_updates_article_text():
    session = _make_session()
    handlers = make_handlers(session)
    handlers["insert"](
        parent_id="n_root", position=1,
        content="NEW. ", description="New",
    )
    assert "NEW." in session.article_text


def test_insert_shifts_subsequent_spans():
    session = _make_session()
    handlers = make_handlers(session)
    # Insert after n_001 (position 1 in parent's children)
    # n_001 ends at 13, so new text inserts at 13
    handlers["insert"](
        parent_id="n_root", position=1,
        content="NEW. ", description="New",
    )
    n002 = session.tree.get_node("n_002")
    # n_002 was at (13,28), now shifted right by 5 (len("NEW. "))
    assert n002.char_span == (18, 33)


# --- split ---

def test_split_creates_two_nodes():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["split"](node_id="n_001", split_at=5)
    assert "left_id" in result
    assert "right_id" in result
    left = session.tree.get_node(result["left_id"])
    right = session.tree.get_node(result["right_id"])
    assert left is not None
    assert right is not None


def test_split_removes_original_node():
    session = _make_session()
    handlers = make_handlers(session)
    handlers["split"](node_id="n_001", split_at=5)
    assert session.tree.get_node("n_001") is None


def test_split_correct_text_content():
    session = _make_session()
    handlers = make_handlers(session)
    # "Hello world. " split at 5 → "Hello" and " world. "
    result = handlers["split"](node_id="n_001", split_at=5)
    left = session.tree.get_node(result["left_id"])
    right = session.tree.get_node(result["right_id"])
    assert left.content == "Hello"
    assert right.content == " world. "


def test_split_correct_char_spans():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["split"](node_id="n_001", split_at=5)
    left = session.tree.get_node(result["left_id"])
    right = session.tree.get_node(result["right_id"])
    assert left.char_span == (0, 5)
    assert right.char_span == (5, 13)


def test_split_nonexistent_returns_error():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["split"](node_id="n_999", split_at=5)
    assert "error" in result


# --- merge ---

def test_merge_creates_combined_node():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["merge"](node_ids=["n_001", "n_002"])
    assert "node_id" in result
    merged = session.tree.get_node(result["node_id"])
    assert merged is not None


def test_merge_combined_content():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["merge"](node_ids=["n_001", "n_002"])
    merged = session.tree.get_node(result["node_id"])
    assert merged.content == "Hello world. Goodbye world. "


def test_merge_removes_originals():
    session = _make_session()
    handlers = make_handlers(session)
    handlers["merge"](node_ids=["n_001", "n_002"])
    assert session.tree.get_node("n_001") is None
    assert session.tree.get_node("n_002") is None


def test_merge_updates_parent_children():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["merge"](node_ids=["n_001", "n_002"])
    root = session.tree.get_node("n_root")
    assert result["node_id"] in root.children_ids
    assert "n_001" not in root.children_ids
    assert "n_002" not in root.children_ids


def test_merge_non_adjacent_returns_error():
    session = _make_session()
    handlers = make_handlers(session)
    result = handlers["merge"](node_ids=["n_001", "n_003"])  # not adjacent
    assert "error" in result
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tree_write.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tools.tree_write'`

- [ ] **Step 3: Implement tree_write.py**

```python
# tools/tree_write.py
from __future__ import annotations
import uuid
from core.session import Session
from models.document_node import DocumentNode


TOOLS = [
    {
        "name": "delete",
        "description": (
            "Delete a node and its text from the document. "
            "Also recursively removes all descendant nodes. "
            "Updates article_text and all char_spans automatically."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string", "description": "The node to delete"},
            },
            "required": ["node_id"],
        },
    },
    {
        "name": "insert",
        "description": (
            "Insert a new leaf node at a specific position within a parent's children list. "
            "position=0 inserts before all existing children. "
            "Updates article_text and all char_spans automatically."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "parent_id": {"type": "string", "description": "ID of the parent node"},
                "position": {"type": "integer", "description": "Index in parent.children_ids to insert at"},
                "content": {"type": "string", "description": "The verbatim text for the new node"},
                "description": {"type": "string", "description": "Node description (topic + logic ≤3 sentences)"},
            },
            "required": ["parent_id", "position", "content", "description"],
        },
    },
    {
        "name": "move",
        "description": (
            "Move a node to a new parent at a specified position. "
            "Equivalent to delete-from-source + insert-at-dest. "
            "The node's content and description are preserved."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "new_parent_id": {"type": "string"},
                "position": {"type": "integer"},
            },
            "required": ["node_id", "new_parent_id", "position"],
        },
    },
    {
        "name": "split",
        "description": (
            "Split a leaf node into two sibling nodes at character offset split_at "
            "(relative to the start of the node's content). "
            "The original node is removed and replaced by two new nodes."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "split_at": {"type": "integer", "description": "Character offset within the node's content"},
            },
            "required": ["node_id", "split_at"],
        },
    },
    {
        "name": "merge",
        "description": (
            "Merge two or more adjacent sibling nodes into one. "
            "node_ids must be in order and must be consecutive siblings under the same parent. "
            "The merged node's content is the concatenation of the originals."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "node_ids": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Ordered list of adjacent sibling node IDs to merge",
                    "minItems": 2,
                },
            },
            "required": ["node_ids"],
        },
    },
]


def make_handlers(session: Session) -> dict:
    return {
        "delete": lambda **kw: _handle_delete(session, kw["node_id"]),
        "insert": lambda **kw: _handle_insert(
            session, kw["parent_id"], kw["position"], kw["content"], kw["description"]),
        "move": lambda **kw: _handle_move(
            session, kw["node_id"], kw["new_parent_id"], kw["position"]),
        "split": lambda **kw: _handle_split(session, kw["node_id"], kw["split_at"]),
        "merge": lambda **kw: _handle_merge(session, kw["node_ids"]),
    }


def _new_id() -> str:
    return f"n_{uuid.uuid4().hex[:6]}"


def _shift_spans(session: Session, from_pos: int, delta: int) -> None:
    """Shift char_span of all nodes relative to a change at from_pos."""
    for node in session.tree.nodes.values():
        s, e = node.char_span
        if s >= from_pos:
            node.char_span = (s + delta, e + delta)
        elif e > from_pos:
            node.char_span = (s, e + delta)


def _remove_subtree(session: Session, node_id: str) -> None:
    """Remove a node and all its descendants from session.tree.nodes."""
    node = session.tree.nodes.get(node_id)
    if node is None:
        return
    for child_id in list(node.children_ids):
        _remove_subtree(session, child_id)
    del session.tree.nodes[node_id]


def _handle_delete(session: Session, node_id: str) -> dict:
    if session.tree is None:
        return {"error": "No tree loaded."}
    node = session.tree.get_node(node_id)
    if node is None:
        return {"error": f"Node '{node_id}' not found."}

    start, end = node.char_span
    delta = start - end  # negative: removal

    # Remove text from article
    session.article_text = session.article_text[:start] + session.article_text[end:]

    # Shift spans of all remaining nodes
    _shift_spans(session, end, delta)

    # Detach from parent
    if node.parent_id:
        parent = session.tree.get_node(node.parent_id)
        if parent and node_id in parent.children_ids:
            parent.children_ids.remove(node_id)

    # Remove node + descendants
    _remove_subtree(session, node_id)

    return {"deleted": node_id, "removed_chars": end - start}


def _handle_insert(session: Session, parent_id: str, position: int,
                   content: str, description: str) -> dict:
    if session.tree is None:
        return {"error": "No tree loaded."}
    parent = session.tree.get_node(parent_id)
    if parent is None:
        return {"error": f"Parent node '{parent_id}' not found."}

    # Determine insertion character position
    pos = min(position, len(parent.children_ids))
    if pos == 0:
        insert_char = parent.char_span[0]
    else:
        prev_sibling_id = parent.children_ids[pos - 1]
        insert_char = session.tree.get_node(prev_sibling_id).char_span[1]

    # Insert text
    session.article_text = (
        session.article_text[:insert_char]
        + content
        + session.article_text[insert_char:]
    )

    # Shift spans of all nodes that start at or after insert_char
    _shift_spans(session, insert_char, len(content))

    # Create new node
    new_id = _new_id()
    new_node = DocumentNode(
        node_id=new_id,
        level="paragraph",
        description=description,
        content=content,
        char_span=(insert_char, insert_char + len(content)),
        parent_id=parent_id,
    )
    session.tree.nodes[new_id] = new_node

    # Insert into parent's children list
    parent.children_ids.insert(pos, new_id)

    return {"node_id": new_id, "char_span": list(new_node.char_span)}


def _handle_move(session: Session, node_id: str, new_parent_id: str, position: int) -> dict:
    if session.tree is None:
        return {"error": "No tree loaded."}
    node = session.tree.get_node(node_id)
    if node is None:
        return {"error": f"Node '{node_id}' not found."}

    # Capture content and description before deletion
    content = node.content or session.article_text[node.char_span[0]:node.char_span[1]]
    description = node.description

    # Delete from current location
    del_result = _handle_delete(session, node_id)
    if "error" in del_result:
        return del_result

    # Re-insert at new location
    ins_result = _handle_insert(session, new_parent_id, position, content, description)
    if "error" in ins_result:
        return ins_result

    return {"moved_to": ins_result["node_id"], "new_parent": new_parent_id}


def _handle_split(session: Session, node_id: str, split_at: int) -> dict:
    if session.tree is None:
        return {"error": "No tree loaded."}
    node = session.tree.get_node(node_id)
    if node is None:
        return {"error": f"Node '{node_id}' not found."}
    if node.children_ids:
        return {"error": f"Cannot split non-leaf node '{node_id}'. Expand it first."}

    start, end = node.char_span
    abs_split = start + split_at

    if abs_split <= start or abs_split >= end:
        return {"error": f"split_at={split_at} is out of range for node content of length {end-start}."}

    left_content = session.article_text[start:abs_split]
    right_content = session.article_text[abs_split:end]

    parent_id = node.parent_id
    parent = session.tree.get_node(parent_id) if parent_id else None
    if parent is None:
        return {"error": "Cannot split root node."}
    idx = parent.children_ids.index(node_id)

    # Remove original node (no text change, just tree restructure)
    parent.children_ids.remove(node_id)
    del session.tree.nodes[node_id]

    # Create left node
    left_id = _new_id()
    left = DocumentNode(
        node_id=left_id, level=node.level,
        description=f"[split-left] {node.description}",
        content=left_content,
        char_span=(start, abs_split),
        parent_id=parent_id,
    )
    session.tree.nodes[left_id] = left

    # Create right node
    right_id = _new_id()
    right = DocumentNode(
        node_id=right_id, level=node.level,
        description=f"[split-right] {node.description}",
        content=right_content,
        char_span=(abs_split, end),
        parent_id=parent_id,
    )
    session.tree.nodes[right_id] = right

    # Insert both into parent at original position
    parent.children_ids.insert(idx, right_id)
    parent.children_ids.insert(idx, left_id)

    return {"left_id": left_id, "right_id": right_id}


def _handle_merge(session: Session, node_ids: list[str]) -> dict:
    if session.tree is None:
        return {"error": "No tree loaded."}
    if len(node_ids) < 2:
        return {"error": "merge requires at least 2 node_ids."}

    nodes = [session.tree.get_node(nid) for nid in node_ids]
    for nid, node in zip(node_ids, nodes):
        if node is None:
            return {"error": f"Node '{nid}' not found."}
        if node.children_ids:
            return {"error": f"Node '{nid}' is not a leaf. Cannot merge non-leaf nodes."}

    # Verify same parent
    parent_ids = {n.parent_id for n in nodes}
    if len(parent_ids) != 1:
        return {"error": "All nodes to merge must share the same parent."}
    parent_id = parent_ids.pop()
    parent = session.tree.get_node(parent_id)

    # Verify consecutive order in parent
    indices = [parent.children_ids.index(nid) for nid in node_ids]
    expected = list(range(indices[0], indices[0] + len(node_ids)))
    if indices != expected:
        return {"error": "Nodes to merge must be consecutive siblings in order."}

    # Concatenate content and spans
    merged_content = "".join(
        n.content if n.content is not None
        else session.article_text[n.char_span[0]:n.char_span[1]]
        for n in nodes
    )
    merged_span = (nodes[0].char_span[0], nodes[-1].char_span[1])

    # Remove originals from tree
    for nid in node_ids:
        del session.tree.nodes[nid]

    # Create merged node
    merged_id = _new_id()
    merged = DocumentNode(
        node_id=merged_id, level=nodes[0].level,
        description=f"[merged] {nodes[0].description}",
        content=merged_content,
        char_span=merged_span,
        parent_id=parent_id,
    )
    session.tree.nodes[merged_id] = merged

    # Replace first occurrence, remove rest from parent
    first_idx = indices[0]
    parent.children_ids = (
        parent.children_ids[:first_idx]
        + [merged_id]
        + parent.children_ids[first_idx + len(node_ids):]
    )

    return {"node_id": merged_id, "merged_count": len(node_ids)}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_tree_write.py -v`
Expected: PASS (25 tests)

- [ ] **Step 5: Commit**

```bash
git add tools/tree_write.py tests/test_tree_write.py
git commit -m "feat: add tree_write tools (delete/insert/move/split/merge with char_span sync)"
```

---

## Task 8: core/agent.py — 通用 Agent Loop

**Files:**
- Create: `core/agent.py`
- Create: `tests/test_agent.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_agent.py
import json
import pytest
from unittest.mock import MagicMock, patch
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
    """
    Build two responses:
    1. An assistant response requesting a tool call
    2. A text response after the tool result is provided
    """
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
        prompt="p", tools=[], handlers={},
        messages=[{"role": "user", "content": "Go."}],
        client=client, model="test-model",
    )
    # Should still complete — error reported back as tool_result
    assert client.messages.create.call_count == 2
    # The second call should have a tool_result with error
    second_call_messages = client.messages.create.call_args_list[1][1]["messages"]
    last_user_msg = second_call_messages[-1]
    assert last_user_msg["role"] == "user"
    result_content = last_user_msg["content"]
    assert any("error" in json.loads(r["content"]).get("error", "") or
               "Unknown" in json.loads(r["content"]).get("error", "")
               for r in result_content)


def test_agent_loop_max_rounds():
    # All responses are tool_use (never ends)
    tool_block = MagicMock()
    tool_block.type = "tool_use"
    tool_block.name = "loop_tool"
    tool_block.id = "t_loop"
    tool_block.input = {}
    resp = MagicMock()
    resp.stop_reason = "tool_use"
    resp.content = [tool_block]

    client = _make_client([resp] * 100)  # infinite tool use

    result = agent_loop(
        prompt="p", tools=[], handlers={"loop_tool": lambda **_: {}},
        messages=[{"role": "user", "content": "Go."}],
        client=client, model="test-model",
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
        client=client, model="test-model",
    )
    # Should not raise; error returned to LLM as tool_result
    assert client.messages.create.call_count == 2
    second_messages = client.messages.create.call_args_list[1][1]["messages"]
    last_user_content = second_messages[-1]["content"]
    result_json = json.loads(last_user_content[0]["content"])
    assert "error" in result_json


def test_agent_loop_messages_accumulate():
    tool_resp, final_resp = _tool_response(
        "t", "id1", {}, "Done."
    )
    client = _make_client([tool_resp, final_resp])
    initial_messages = [{"role": "user", "content": "Start."}]

    agent_loop(
        prompt="p", tools=[], handlers={"t": lambda **_: {}},
        messages=initial_messages,
        client=client, model="test-model",
    )
    # Original messages list should NOT be mutated (agent_loop copies it)
    assert len(initial_messages) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_agent.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.agent'`

- [ ] **Step 3: Implement core/agent.py**

```python
# core/agent.py
from __future__ import annotations
import json
from anthropic import Anthropic

TOKEN_THRESHOLD = 80_000
COMPACT_KEEP_RECENT = 4   # keep last N message pairs when compacting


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
            messages=messages,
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
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(result, ensure_ascii=False, default=str),
            })

        messages.append({"role": "user", "content": tool_results})

    return f"[agent_loop: max_rounds ({max_rounds}) reached without final response]"


def _maybe_compact(messages: list[dict], client: Anthropic, model: str, system: str) -> None:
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
    messages.append({
        "role": "user",
        "content": f"[Conversation summary — treat as ground truth]:\n{summary}",
    })
    messages.append({
        "role": "assistant",
        "content": "Understood. I have the full context from the summary above.",
    })
    messages.extend(recent)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_agent.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add core/agent.py tests/test_agent.py
git commit -m "feat: add agent_loop (single tool-use loop with microcompact)"
```

---

## Task 9: tools/tree_expand.py — parse_from_text + expand（含 LLM call）

**Files:**
- Create: `tools/tree_expand.py`
- Create: `tests/test_tree_expand.py`

> **Note:** These tools make real LLM calls internally. Tests use mocks.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_tree_expand.py
import json
import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path
from core.session import Session
from tools.tree_expand import make_handlers, TOOLS, _extract_json


# --- _extract_json helper ---

def test_extract_json_from_markdown():
    text = '```json\n{"root_id": "n_001", "nodes": {}}\n```'
    data = _extract_json(text)
    assert data["root_id"] == "n_001"


def test_extract_json_raw():
    text = '{"root_id": "n_abc", "nodes": {}}'
    data = _extract_json(text)
    assert data["root_id"] == "n_abc"


def test_extract_json_with_surrounding_text():
    text = 'Here is the result:\n{"root_id": "n_x", "nodes": {}}\nDone.'
    data = _extract_json(text)
    assert data["root_id"] == "n_x"


def test_extract_json_raises_on_no_json():
    with pytest.raises(ValueError):
        _extract_json("No JSON here at all.")


# --- TOOLS schema ---

def test_tools_schema_names():
    names = {t["name"] for t in TOOLS}
    assert names == {"parse_from_text", "expand"}


# --- parse_from_text ---

SAMPLE_TREE_JSON = {
    "root_id": "n_root",
    "nodes": {
        "n_root": {
            "node_id": "n_root", "level": "article",
            "description": "An article about testing.",
            "content": None, "char_span": [0, 27],
            "parent_id": None, "children_ids": ["n_001", "n_002"],
            "is_expanded": False,
        },
        "n_001": {
            "node_id": "n_001", "level": "paragraph",
            "description": "First para.",
            "content": "Hello world. ", "char_span": [0, 13],
            "parent_id": "n_root", "children_ids": [],
            "is_expanded": False,
        },
        "n_002": {
            "node_id": "n_002", "level": "paragraph",
            "description": "Second para.",
            "content": "Goodbye world.", "char_span": [13, 27],
            "parent_id": "n_root", "children_ids": [],
            "is_expanded": False,
        },
    }
}


def _mock_client(json_response: dict):
    block = MagicMock()
    block.text = f"```json\n{json.dumps(json_response)}\n```"
    resp = MagicMock()
    resp.content = [block]
    client = MagicMock()
    client.messages.create.return_value = resp
    return client


def test_parse_from_text_builds_tree():
    client = _mock_client(SAMPLE_TREE_JSON)
    session = Session(article_text="Hello world. Goodbye world.", workdir=Path("."))
    handlers = make_handlers(session, client, "test-model")
    result = handlers["parse_from_text"]()
    assert "error" not in result
    assert session.tree is not None
    assert session.tree.root_id == "n_root"
    assert len(session.tree.nodes) == 3


def test_parse_from_text_returns_outline():
    client = _mock_client(SAMPLE_TREE_JSON)
    session = Session(article_text="Hello world. Goodbye world.", workdir=Path("."))
    handlers = make_handlers(session, client, "test-model")
    result = handlers["parse_from_text"]()
    assert "node_count" in result
    assert result["node_count"] == 3
    assert "outline" in result


# --- expand ---

EXPANDED_CHILDREN_JSON = {
    "root_id": "n_expand_root",
    "nodes": {
        "n_expand_root": {
            "node_id": "n_expand_root", "level": "paragraph",
            "description": "Expanded root.",
            "content": None, "char_span": [0, 13],
            "parent_id": None, "children_ids": ["n_s1", "n_s2"],
            "is_expanded": True,
        },
        "n_s1": {
            "node_id": "n_s1", "level": "union",
            "description": "First sentence.",
            "content": "Hello ", "char_span": [0, 6],
            "parent_id": "n_expand_root", "children_ids": [],
            "is_expanded": False,
        },
        "n_s2": {
            "node_id": "n_s2", "level": "union",
            "description": "Second sentence.",
            "content": "world.", "char_span": [6, 12],
            "parent_id": "n_expand_root", "children_ids": [],
            "is_expanded": False,
        },
    }
}


def test_expand_adds_children_to_tree():
    from models.document_node import DocumentNode
    from models.document_tree import DocumentTree

    # Build session with a tree containing one expandable node
    node = DocumentNode("n_001", "paragraph", "Para", "Hello world.", (0, 12), "n_root")
    root = DocumentNode("n_root", "article", "Root", None, (0, 12), None, ["n_001"])
    tree = DocumentTree("n_root", {"n_root": root, "n_001": node})
    session = Session(article_text="Hello world.", workdir=Path("."), tree=tree)

    client = _mock_client(EXPANDED_CHILDREN_JSON)
    handlers = make_handlers(session, client, "test-model")
    result = handlers["expand"](node_id="n_001")

    assert "error" not in result
    assert result["expanded_node"] == "n_001"
    assert len(result["new_children"]) == 2

    # Children should now exist in tree
    for child_id in result["new_children"]:
        assert session.tree.get_node(child_id) is not None


def test_expand_marks_node_as_expanded():
    from models.document_node import DocumentNode
    from models.document_tree import DocumentTree

    node = DocumentNode("n_001", "paragraph", "Para", "Hello world.", (0, 12), "n_root")
    root = DocumentNode("n_root", "article", "Root", None, (0, 12), None, ["n_001"])
    tree = DocumentTree("n_root", {"n_root": root, "n_001": node})
    session = Session(article_text="Hello world.", workdir=Path("."), tree=tree)

    client = _mock_client(EXPANDED_CHILDREN_JSON)
    handlers = make_handlers(session, client, "test-model")
    handlers["expand"](node_id="n_001")

    node = session.tree.get_node("n_001")
    assert node.is_expanded is True


def test_expand_already_expanded_returns_status():
    from models.document_node import DocumentNode
    from models.document_tree import DocumentTree

    node = DocumentNode("n_001", "paragraph", "Para", "Hello world.", (0, 12), "n_root",
                        is_expanded=True)
    root = DocumentNode("n_root", "article", "Root", None, (0, 12), None, ["n_001"])
    tree = DocumentTree("n_root", {"n_root": root, "n_001": node})
    session = Session(article_text="Hello world.", workdir=Path("."), tree=tree)

    client = MagicMock()
    handlers = make_handlers(session, client, "test-model")
    result = handlers["expand"](node_id="n_001")

    assert result["status"] == "already_expanded"
    client.messages.create.assert_not_called()


def test_expand_adjusts_char_spans():
    """Children returned by LLM have spans relative to 0; expand must offset them."""
    from models.document_node import DocumentNode
    from models.document_tree import DocumentTree

    # n_001 starts at char 10, not 0
    node = DocumentNode("n_001", "paragraph", "Para", "Hello world.", (10, 22), "n_root")
    root = DocumentNode("n_root", "article", "Root", None, (0, 22), None, ["n_001"])
    tree = DocumentTree("n_root", {"n_root": root, "n_001": node})
    session = Session(article_text="0123456789Hello world.", workdir=Path("."), tree=tree)

    client = _mock_client(EXPANDED_CHILDREN_JSON)  # children span [0,6] and [6,12]
    handlers = make_handlers(session, client, "test-model")
    result = handlers["expand"](node_id="n_001")

    for child_id in result["new_children"]:
        child = session.tree.get_node(child_id)
        # Spans must be offset by 10 (start of parent node)
        assert child.char_span[0] >= 10
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tree_expand.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tools.tree_expand'`

- [ ] **Step 3: Implement tree_expand.py**

```python
# tools/tree_expand.py
from __future__ import annotations
import json
import re
from anthropic import Anthropic

from core.session import Session
from models.document_node import DocumentNode
from models.document_tree import DocumentTree


TOOLS = [
    {
        "name": "parse_from_text",
        "description": (
            "Parse session.article_text into a DocumentTree. "
            "Call exactly once at the start of PARSE phase. "
            "Writes the resulting tree to session.tree."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "expand",
        "description": (
            "Lazily expand a node into finer-grained child nodes. "
            "Use when the current node's granularity is too coarse for the required modification. "
            "Pass hint to guide granularity (e.g. 'sentence level'). "
            "Does nothing if node is already expanded."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string", "description": "The node ID to expand"},
                "hint": {"type": "string", "description": "Optional granularity hint"},
            },
            "required": ["node_id"],
        },
    },
]

_PARSE_SYSTEM = """\
You are a document structure parser. Parse the given text into a hierarchical DocumentTree.

Output a single JSON object with this exact schema:
{
  "root_id": "<node_id>",
  "nodes": {
    "<node_id>": {
      "node_id": "<string, format: n_XXXXXX>",
      "level": "<free string: article/section/subsection/paragraph/union/...>",
      "description": "<1 topic sentence + 1-2 logic structure sentences, total ≤3 sentences>",
      "content": "<verbatim text for leaf nodes ONLY; null for structural nodes>",
      "char_span": [<start>, <end>],
      "parent_id": "<parent node_id or null for root>",
      "children_ids": ["<child_node_id>", ...],
      "is_expanded": false
    }
  }
}

Rules:
- char_span is [start, end) character positions in the input text (0-indexed)
- Leaf nodes (paragraph/union/sentence level): content = verbatim text, children_ids = []
- Structural nodes (article/section/subsection): content = null, children_ids = non-empty
- Spans of siblings must be contiguous and non-overlapping
- description: topic sentence + internal logic (how sub-parts connect). ≤3 sentences total.
- Output ONLY the JSON, no extra commentary.
"""


def make_handlers(session: Session, client: Anthropic, model: str) -> dict:
    return {
        "parse_from_text": lambda **_: _handle_parse(session, client, model),
        "expand": lambda **kw: _handle_expand(
            session, client, model, kw["node_id"], kw.get("hint", "")
        ),
    }


def _handle_parse(session: Session, client: Anthropic, model: str) -> dict:
    response = client.messages.create(
        model=model,
        max_tokens=4096,
        system=_PARSE_SYSTEM,
        messages=[{
            "role": "user",
            "content": f"Parse this text into a DocumentTree:\n\n{session.article_text}",
        }],
    )
    raw = response.content[0].text
    data = _extract_json(raw)
    tree = _build_tree(data)
    session.tree = tree
    return {
        "status": "ok",
        "node_count": len(tree.nodes),
        "outline": tree.get_outline(),
    }


def _handle_expand(session: Session, client: Anthropic, model: str,
                   node_id: str, hint: str) -> dict:
    if session.tree is None:
        return {"error": "No tree loaded. Call parse_from_text first."}
    node = session.tree.get_node(node_id)
    if node is None:
        return {"error": f"Node '{node_id}' not found."}
    if node.is_expanded:
        return {"status": "already_expanded", "node_id": node_id}

    start, end = node.char_span
    text_segment = session.article_text[start:end]
    hint_line = f"\nHint: {hint}" if hint else ""

    response = client.messages.create(
        model=model,
        max_tokens=4096,
        system=_PARSE_SYSTEM,
        messages=[{
            "role": "user",
            "content": (
                f"Expand this node into sub-nodes.{hint_line}\n"
                f"Parent node description: {node.description}\n"
                f"This text starts at character {start} in the full article.\n"
                f"Char spans in your output must be RELATIVE TO 0 (starting from 0), "
                f"covering [0, {end - start}). The system will offset them automatically.\n\n"
                f"Text to expand:\n{text_segment}"
            ),
        }],
    )
    raw = response.content[0].text
    data = _extract_json(raw)

    # Offset all char_spans by `start` (LLM returns relative spans)
    for n in data["nodes"].values():
        s, e = n["char_span"]
        n["char_span"] = [s + start, e + start]

    # Merge new children into existing tree
    new_root_data = data["nodes"][data["root_id"]]
    new_children_ids = new_root_data.get("children_ids", [])

    node.children_ids = new_children_ids
    node.is_expanded = True

    for nid, ndata in data["nodes"].items():
        if nid == data["root_id"]:
            continue
        child = DocumentNode(
            node_id=ndata["node_id"],
            level=ndata["level"],
            description=ndata["description"],
            content=ndata.get("content"),
            char_span=tuple(ndata["char_span"]),
            parent_id=node_id,
            children_ids=ndata.get("children_ids", []),
            is_expanded=ndata.get("is_expanded", False),
        )
        session.tree.nodes[child.node_id] = child

    return {
        "status": "ok",
        "expanded_node": node_id,
        "new_children": new_children_ids,
    }


def _build_tree(data: dict) -> DocumentTree:
    nodes: dict[str, DocumentNode] = {}
    for nid, ndata in data["nodes"].items():
        nodes[nid] = DocumentNode(
            node_id=ndata["node_id"],
            level=ndata["level"],
            description=ndata["description"],
            content=ndata.get("content"),
            char_span=tuple(ndata["char_span"]),
            parent_id=ndata.get("parent_id"),
            children_ids=ndata.get("children_ids", []),
            is_expanded=ndata.get("is_expanded", False),
        )
    return DocumentTree(root_id=data["root_id"], nodes=nodes)


def _extract_json(text: str) -> dict:
    """Extract JSON from LLM response, handling markdown code fences."""
    match = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    if match:
        return json.loads(match.group(1))
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        return json.loads(text[start:end])
    raise ValueError(f"Could not extract JSON from LLM response (first 200 chars): {text[:200]!r}")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_tree_expand.py -v`
Expected: PASS (13 tests)

- [ ] **Step 5: Commit**

```bash
git add tools/tree_expand.py tests/test_tree_expand.py
git commit -m "feat: add tree_expand tools (parse_from_text + lazy expand with LLM)"
```

---

## Task 10: core/phase_configs.py + prompts/ — 阶段配置与提示词

**Files:**
- Create: `core/phase_configs.py`
- Create: `prompts/lead.py`
- Create: `prompts/parse.py`
- Create: `prompts/plan.py`
- Create: `prompts/localize.py`
- Create: `prompts/execute.py`
- Create: `tests/test_phase_configs.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_phase_configs.py
import pytest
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_phase_configs.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.phase_configs'`

- [ ] **Step 3: Write all prompt files and phase_configs.py**

`prompts/lead.py`:
```python
LEAD = """\
You are the Lead Agent for Dendrite-v2, an agent-based document modification system.

## Your Role
Orchestrator + Evaluator. You drive the full session by calling `transition` to spawn
phase sub-agents, evaluating their summaries, and interacting with the human at defined
checkpoints via `emit_request`.

## Session Flow
1. transition("PARSE")           → evaluate tree summary
2. emit_request("PARSE", summary) → human checkpoint ①
3. transition("PLAN")            → evaluate task list
4. emit_request("PLAN", summary)  → human checkpoint ② (handle reject+retry)
5. For each PENDING task in task_list():
   a. transition("LOCALIZE", task_id=<id>) → evaluate localization
   b. transition("EXECUTE",  task_id=<id>) → evaluate execution result
   c. If execution failed: retry transition("EXECUTE") or backtrack to LOCALIZE
6. emit_request("EXECUTE", final_summary) → human checkpoint ③

## Evaluation Criteria
- PARSE: Are the number of nodes reasonable? Does the outline structure match the article?
- PLAN: Are tasks well-scoped? Is ops_hint sensible? No duplicates?
- LOCALIZE: Are target_nodes precise enough? Is the granularity correct for ops_hint?
- EXECUTE: Did git_commit succeed? Is the change minimal and correct?

## Rules
- ALWAYS evaluate the sub-agent summary BEFORE calling emit_request.
- If your evaluation fails: retry transition WITHOUT calling emit_request first.
- On reject+feedback: pass the feedback as part of the next transition call.
- Loop LOCALIZE→EXECUTE for each task WITHOUT interrupting the human between tasks.
- In auto-accept mode, emit_request returns immediately — session runs unattended.
"""
```

`prompts/parse.py`:
```python
PARSE = """\
You are the Parse Agent for Dendrite-v2.

## Your Task
Call `parse_from_text()` to build a DocumentTree from the article already loaded in session.
The tool makes a single LLM call and writes the tree to session.tree.

## After Parsing
Review the returned outline. Check:
- Does the root span the whole article?
- Are the top-level sections reasonable?
- Are there at least 2 levels of hierarchy for a multi-section document?

If the structure looks wrong, note it in your summary so the Lead can evaluate.
Do NOT call expand here — that happens in LOCALIZE.

## description Quality Rules (enforced during parse)
Each node description must contain:
1. ONE topic sentence: what this section is about
2. ONE or TWO logic-structure sentences: how the internal content flows
   - Argument:引起 → 观点 → 证明
   - Explanation: 定义 → 发展/分类 → 特点
   - Narrative: 背景 → 发展 → 转折 → 解决
   - Leaf node: first ~50 chars of content + logical role label
Total ≤ 3 sentences. Do NOT just summarize the topic in one line.

## Return
End your response with a summary:
"Parsed successfully. N nodes total. Root: [root_description]. Sections: [list of top-level sections]."
"""
```

`prompts/plan.py`:
```python
PLAN = """\
You are the Plan Agent for Dendrite-v2.

## Your Task
Read the document outline and the user's revision request, then create EditTasks.

## Process
1. Call get_tree_outline() to understand the document structure.
2. Read the revision request carefully.
3. For each independent unit of change, call task_create().

## EditTask Rules
- description: Plain-language description of what needs to change.
- granularity: The level at which the change will happen (paragraph, sentence, section, etc.).
- ops_hint: Comma-separated list of atomic ops from: delete, insert, move, split, merge.
  - "shorten X" → delete (or split + delete)
  - "restructure order" → move
  - "combine Y and Z" → merge
  - "add new content" → insert
  - "break long para" → split
- target_nodes: Fill this if the target is unambiguous from the outline (e.g. a specific section).

## Scoping Rules
- One task per coherent change unit. Don't bundle unrelated changes.
- "Shorten the introduction" = 1 task. Don't split into "delete sentence 1", "delete sentence 2".
- If two changes are sequential and interdependent, they're one task.

## Return
End your response with a summary:
"Created N tasks: [task_id: description (ops_hint)] for each."
"""
```

`prompts/localize.py`:
```python
LOCALIZE = """\
You are the Localize Agent for Dendrite-v2.

## Your Task
Given a specific EditTask (by task_id), find the precise leaf nodes that need to be modified.

## Process
1. task_get(task_id) → read description, granularity, ops_hint, any existing target_nodes.
2. get_tree_outline() → identify which top-level branch contains the target.
3. get_node_meta(node_id) → navigate down the tree.
4. If current granularity is too coarse: expand(node_id, hint) → repeat navigation.
5. Once target nodes are precise leaf nodes matching the task's granularity:
   task_update(task_id, status="localized", target_nodes=[...])

## When to expand
- Task granularity is "sentence" or "union" but node is "paragraph" or larger.
- The node description covers more content than the task targets.

## When NOT to expand
- The node's description already matches the modification scope exactly.
- The task is "delete this section" — section-level precision is enough.
- Expanding would burn tokens for no gain (change can be done at current granularity).

## Return
End with:
"Localized [task_id]: target_nodes=[n_xxx, n_yyy] at [level]. Rationale: [why]."
"""
```

`prompts/execute.py`:
```python
EXECUTE = """\
You are the Execute Agent for Dendrite-v2.

## Your Task
Apply atomic modification operations for a specific EditTask and commit the result.

## Process
1. task_get(task_id) → read description, ops_hint, target_nodes.
2. get_node_content(node_id) for each target_node → read the verbatim text.
3. Apply operations in order based on ops_hint:
   - delete(node_id): removes the node and its text entirely.
   - insert(parent_id, position, content, description): adds new text node.
   - move(node_id, new_parent_id, position): relocates a node.
   - split(node_id, split_at): divides one node into two siblings.
   - merge(node_ids): combines adjacent siblings into one.
4. git_commit(task_id, description) → saves commit hash.
5. task_update(task_id, status="done", commit_hash=<hash>)

## Key Constraints
- Only touch nodes in target_nodes. Do not modify any other nodes.
- The modification must be minimal: change only what the task description says.
- After all operations, the resulting text must be grammatically correct and coherent.
- If you realize the localization was wrong (target_nodes don't match), report it in your
  summary so Lead can decide to re-localize.

## Return
End with:
"Executed [task_id]: applied [ops]. Commit: [hash]. Change: [brief description]."
"""
```

`core/phase_configs.py`:
```python
from __future__ import annotations
from anthropic import Anthropic

from core.session import Session
from core.state_machine import State
from tools import tree_read, tree_write, tree_expand, task_ops, git_ops
import prompts.lead as _lead
import prompts.parse as _parse
import prompts.plan as _plan
import prompts.localize as _localize
import prompts.execute as _execute

# Each entry: (system_prompt_str, tool_schema_list)
PHASE_CONFIGS: dict[State, tuple[str, list[dict]]] = {
    State.PARSE: (
        _parse.PARSE,
        [*tree_expand.TOOLS],
    ),
    State.PLAN: (
        _plan.PLAN,
        [*tree_read.TOOLS, *task_ops.TOOLS],
    ),
    State.LOCALIZE: (
        _localize.LOCALIZE,
        [*tree_read.TOOLS, *tree_expand.TOOLS, *task_ops.TOOLS],
    ),
    State.EXECUTE: (
        _execute.EXECUTE,
        [*tree_read.TOOLS, *tree_write.TOOLS, *git_ops.TOOLS, *task_ops.TOOLS],
    ),
}


def make_all_handlers(
    session: Session,
    task_manager: task_ops.TaskManager,
    client: Anthropic,
    model: str,
) -> dict:
    """Return the full merged handler dict for all tools."""
    return {
        **tree_read.make_handlers(session),
        **tree_expand.make_handlers(session, client, model),
        **tree_write.make_handlers(session),
        **task_ops.make_handlers(task_manager),
        **git_ops.make_handlers(session),
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_phase_configs.py -v`
Expected: PASS (9 tests)

- [ ] **Step 5: Commit**

```bash
git add core/phase_configs.py prompts/lead.py prompts/parse.py prompts/plan.py prompts/localize.py prompts/execute.py tests/test_phase_configs.py
git commit -m "feat: add phase_configs and all prompt files (lead/parse/plan/localize/execute)"
```

---

## Task 11: main.py — REPL 入口 + Lead Agent

**Files:**
- Create: `main.py`
- Create: `tests/test_main.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_main.py
import json
import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path


def _text_response(text):
    block = MagicMock()
    block.type = "text"
    block.text = text
    resp = MagicMock()
    resp.stop_reason = "end_turn"
    resp.content = [block]
    return resp


def test_run_session_returns_session_object(tmp_path):
    from main import run_session

    client = MagicMock()
    client.messages.create.return_value = _text_response(
        "Session complete. All tasks done."
    )

    session = run_session(
        article_text="Hello world.",
        revision_request="Make it shorter.",
        auto_accept=True,
        workdir=tmp_path,
        client=client,
        model="test-model",
    )
    assert session is not None
    assert session.article_text == "Hello world."


def test_run_session_lead_agent_called(tmp_path):
    from main import run_session

    client = MagicMock()
    client.messages.create.return_value = _text_response("Done.")

    run_session(
        article_text="Test article.",
        revision_request="Fix grammar.",
        auto_accept=True,
        workdir=tmp_path,
        client=client,
        model="test-model",
    )
    assert client.messages.create.called


def test_run_session_creates_tasks_dir(tmp_path):
    from main import run_session

    client = MagicMock()
    client.messages.create.return_value = _text_response("Done.")

    run_session(
        article_text="Article.",
        revision_request="Edit it.",
        auto_accept=True,
        workdir=tmp_path,
        client=client,
        model="test-model",
    )
    assert (tmp_path / ".tasks").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_main.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'main'` or `cannot import name 'run_session'`

- [ ] **Step 3: Implement main.py**

```python
#!/usr/bin/env python3
"""Dendrite-v2 — REPL / CLI entry point."""
from __future__ import annotations
import json
import os
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

from core.agent import agent_loop
from core.gate import Gate
from core.phase_configs import PHASE_CONFIGS, make_all_handlers
from core.session import Session
from core.state_machine import State, StateMachine
from tools.task_ops import TaskManager
import prompts.lead as _lead
import tools.task_ops as task_ops_module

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
) -> Session:
    workdir = workdir or Path.cwd()
    client = client or Anthropic()
    model = model or os.environ.get("MODEL_ID", "claude-3-5-sonnet-20241022")

    session = Session(article_text=article_text, workdir=workdir)
    gate = Gate(auto_accept=auto_accept)
    sm = StateMachine()
    task_manager = TaskManager(workdir / ".tasks")
    all_handlers = make_all_handlers(session, task_manager, client, model)

    def handle_transition(target_state: str, task_id: str = "", feedback: str = "") -> str:
        state = State[target_state]
        sm.transition(state)
        prompt, phase_tools = PHASE_CONFIGS[state]
        tool_names = {t["name"] for t in phase_tools}
        phase_handlers = {k: v for k, v in all_handlers.items() if k in tool_names}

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
        return summary

    def handle_emit_request(phase: str, summary: str) -> dict:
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
        return {"task_id": task.task_id, "status": task.status.value}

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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_main.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Run the full test suite to confirm everything passes**

Run: `pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 6: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "feat: add main.py REPL + Lead Agent orchestration (run_session)"
```

---

## Self-Review Checklist

### Spec Coverage

| Spec Requirement | Covered by Task |
|-----------------|----------------|
| DocumentNode dataclass | Task 2 |
| DocumentTree (get_node, get_outline, to/from_json) | Task 2 |
| EditTask + EditStatus enum | Task 2 |
| Session(article_text, workdir, tree) | Task 3 |
| get_tree_outline / get_node_meta / get_node_content | Task 3 |
| State enum + VALID_TRANSITIONS | Task 4 |
| Gate (auto/manual accept) | Task 4 |
| TaskManager CRUD + .tasks/ persistence | Task 5 |
| task_create / task_update / task_list / task_get | Task 5 |
| git_commit / git_revert / git_log | Task 6 |
| delete / insert / move / split / merge | Task 7 |
| char_span one-directional consistency | Task 7 |
| agent_loop (single implementation, tool-use loop) | Task 8 |
| microcompact (_maybe_compact) | Task 8 |
| parse_from_text (LLM call → DocumentTree) | Task 9 |
| expand (lazy load, char_span offset) | Task 9 |
| PHASE_CONFIGS (state → prompt + tools) | Task 10 |
| make_all_handlers (merged handler dict) | Task 10 |
| Lead Agent prompts + all phase prompts | Task 10 |
| run_session (Lead loop + state machine) | Task 11 |
| REPL entry point (main()) | Task 11 |
| Request-response gate (human checkpoints) | Task 11 |

### Type Consistency Check

All types used consistently across tasks:
- `node_id: str` in all tools ✅
- `task_id: str` in all tools ✅
- `char_span: tuple[int, int]` in models, `list[int, int]` in JSON output ✅
- `make_handlers(session)` for pure tools, `make_handlers(session, client, model)` for tree_expand ✅
- `TaskManager` passed directly to `task_ops.make_handlers()` (not Session) ✅

### Placeholder Check

No TBD, no "similar to task N", no incomplete steps ✅
