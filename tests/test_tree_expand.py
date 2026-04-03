import json
import pytest
from unittest.mock import MagicMock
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
