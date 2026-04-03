import pytest
from pathlib import Path
from models.document_node import DocumentNode
from models.document_tree import DocumentTree
from core.session import Session
from tools.tree_write import make_handlers, TOOLS


def _make_session(text=None):
    """Article: 'Hello world. Goodbye world. See you later.'
       n_root: [0, 42)  (article, no content)
         n_001: [0, 13)  'Hello world. '
         n_002: [13, 28) 'Goodbye world. '
         n_003: [28, 42) 'See you later.'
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
