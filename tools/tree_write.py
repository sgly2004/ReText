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
            "Equivalent to delete-from-source + insert-at-dest."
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
            "node_ids must be in order and consecutive under the same parent."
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

    # Shift spans of all remaining nodes (shift from end position, not start)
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

    pos = min(position, len(parent.children_ids))
    if pos == 0:
        insert_char = parent.char_span[0]
    else:
        prev_sibling_id = parent.children_ids[pos - 1]
        insert_char = session.tree.get_node(prev_sibling_id).char_span[1]

    session.article_text = (
        session.article_text[:insert_char]
        + content
        + session.article_text[insert_char:]
    )

    _shift_spans(session, insert_char, len(content))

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
    parent.children_ids.insert(pos, new_id)

    return {"node_id": new_id, "char_span": list(new_node.char_span)}


def _handle_move(session: Session, node_id: str, new_parent_id: str, position: int) -> dict:
    if session.tree is None:
        return {"error": "No tree loaded."}
    node = session.tree.get_node(node_id)
    if node is None:
        return {"error": f"Node '{node_id}' not found."}

    content = node.content or session.article_text[node.char_span[0]:node.char_span[1]]
    description = node.description

    del_result = _handle_delete(session, node_id)
    if "error" in del_result:
        return del_result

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
        return {"error": f"Cannot split non-leaf node '{node_id}'."}

    start, end = node.char_span
    abs_split = start + split_at

    if abs_split <= start or abs_split >= end:
        return {"error": f"split_at={split_at} is out of range for node content of length {end - start}."}

    left_content = session.article_text[start:abs_split]
    right_content = session.article_text[abs_split:end]

    parent_id = node.parent_id
    parent = session.tree.get_node(parent_id) if parent_id else None
    if parent is None:
        return {"error": "Cannot split root node."}
    idx = parent.children_ids.index(node_id)

    parent.children_ids.remove(node_id)
    del session.tree.nodes[node_id]

    left_id = _new_id()
    left = DocumentNode(
        node_id=left_id, level=node.level,
        description=f"[split-left] {node.description}",
        content=left_content,
        char_span=(start, abs_split),
        parent_id=parent_id,
    )
    session.tree.nodes[left_id] = left

    right_id = _new_id()
    right = DocumentNode(
        node_id=right_id, level=node.level,
        description=f"[split-right] {node.description}",
        content=right_content,
        char_span=(abs_split, end),
        parent_id=parent_id,
    )
    session.tree.nodes[right_id] = right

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
            return {"error": f"Node '{nid}' is not a leaf."}

    parent_ids = {n.parent_id for n in nodes}
    if len(parent_ids) != 1:
        return {"error": "All nodes to merge must share the same parent."}
    parent_id = parent_ids.pop()
    parent = session.tree.get_node(parent_id)

    indices = [parent.children_ids.index(nid) for nid in node_ids]
    expected = list(range(indices[0], indices[0] + len(node_ids)))
    if indices != expected:
        return {"error": "Nodes to merge must be consecutive siblings in order."}

    merged_content = "".join(
        n.content if n.content is not None
        else session.article_text[n.char_span[0]:n.char_span[1]]
        for n in nodes
    )
    merged_span = (nodes[0].char_span[0], nodes[-1].char_span[1])

    for nid in node_ids:
        del session.tree.nodes[nid]

    merged_id = _new_id()
    merged = DocumentNode(
        node_id=merged_id, level=nodes[0].level,
        description=f"[merged] {nodes[0].description}",
        content=merged_content,
        char_span=merged_span,
        parent_id=parent_id,
    )
    session.tree.nodes[merged_id] = merged

    first_idx = indices[0]
    parent.children_ids = (
        parent.children_ids[:first_idx]
        + [merged_id]
        + parent.children_ids[first_idx + len(node_ids):]
    )

    return {"node_id": merged_id, "merged_count": len(node_ids)}
