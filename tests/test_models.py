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
