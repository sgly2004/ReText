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
