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
