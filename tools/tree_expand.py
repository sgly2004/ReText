from __future__ import annotations
import json
import re

from anthropic import Anthropic

from core.session import Session
from models.document_node import DocumentNode
from models.document_tree import DocumentTree

# Maximum chars per parse chunk (~5 k tokens of article text, safe for 8 k output budget)
CHUNK_MAX_CHARS = 20_000

TOOLS = [
    {
        "name": "parse_from_text",
        "description": (
            "Parse session.article_text into a DocumentTree in ONE call. "
            "Use ONLY for short articles (≤ 20 000 chars). "
            "For longer articles call split_article → parse_chunk × N → merge_chunks instead."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "split_article",
        "description": (
            "Split session.article_text into manageable chunks at natural boundaries "
            "(markdown headers or paragraph breaks, max ~20 000 chars each). "
            "Returns a list of chunks with chunk_id, offset, length, and a short preview. "
            "Call this first when article_text > 20 000 chars."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "max_chars": {
                    "type": "integer",
                    "description": "Max characters per chunk (default 20000)",
                },
            },
            "required": [],
        },
    },
    {
        "name": "parse_chunk",
        "description": (
            "Parse one chunk (identified by chunk_id from split_article) into a sub-tree. "
            "Call this for every chunk returned by split_article, then call merge_chunks."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "chunk_id": {"type": "string", "description": "Chunk ID from split_article"},
            },
            "required": ["chunk_id"],
        },
    },
    {
        "name": "merge_chunks",
        "description": (
            "Merge all parsed chunk sub-trees (from parse_chunk calls) into one complete "
            "DocumentTree and write it to session.tree. "
            "Call this only after ALL chunks have been parsed with parse_chunk."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "reconcile_boundaries",
        "description": (
            "Use LLM to detect and fix semantically split nodes at chunk boundaries. "
            "For each adjacent chunk pair, inspects the last 2 top-level nodes of chunk i "
            "and the first 2 top-level nodes of chunk i+1. If any pair was accidentally split "
            "by the chunk boundary, merges them into a new structural parent node. "
            "Call this AFTER merge_chunks to clean up boundary artefacts."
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

# ── Shared LLM prompt for structural parsing ──────────────────────────────────

_PARSE_SYSTEM = """\
You are a document structure parser. Parse the given text into a hierarchical DocumentTree.

Output a single JSON object with this exact schema:
{
  "root_id": "<node_id>",
  "nodes": {
    "<node_id>": {
      "node_id": "<string, format: n_XXXXXX>",
      "level": "<see Level Rules below>",
      "description": "<1 topic sentence + 1-2 logic structure sentences, total ≤3 sentences>",
      "content": "<verbatim text for leaf nodes ONLY; null for structural nodes>",
      "char_span": [<start>, <end>],
      "parent_id": "<parent node_id or null for root>",
      "children_ids": ["<child_node_id>", ...],
      "is_expanded": false
    }
  }
}

## Level Rules
- Choose levels that match the ACTUAL structure of the text. Do NOT impose extra hierarchy levels that do not exist.
- Typical hierarchy (use only what genuinely exists): article → section → subsection → paragraph → sentence
- If the text has no section/subsection structure (e.g. a single continuous passage or a few paragraphs), the root's direct children should be paragraph-level nodes — do NOT invent section wrappers.
- Leaf nodes (no children) represent the finest meaningful unit in the initial parse:
  - "paragraph": a self-contained paragraph (separated by a blank line or a clear topic shift)
  - "union": a semantically atomic multi-sentence block within a paragraph
  - Do NOT label a leaf node "section" or "subsection" — those labels are reserved for structural (non-leaf) nodes with children.

## Span Rules (CRITICAL — violations cause broken highlighting)
- char_span is [start, end) character positions in the input text (0-indexed).
- The ROOT node's char_span MUST be [0, <total length of input text>].
- A structural node's char_span must be EXACTLY and FULLY covered by its children end-to-end:
  - children[0].char_span[0] == parent.char_span[0]
  - children[-1].char_span[1] == parent.char_span[1]
  - For each adjacent pair: children[i].char_span[1] == children[i+1].char_span[0]
  - No gaps, no overlaps, no child span extending beyond its parent's bounds.
- Every character in the input must belong to exactly one leaf node's content.

## Content Rules
- Leaf nodes (children_ids = []): content = verbatim text exactly matching input[char_span[0]:char_span[1]]
- Structural nodes (children_ids non-empty): content = null

## Description Rules
- description: 1 topic sentence describing what this section is about + 1-2 sentences describing its internal logic (how its sub-parts connect or what progression it follows). Total ≤3 sentences.

Output ONLY the JSON. No extra commentary.
"""


# ── Handler factory ───────────────────────────────────────────────────────────

def make_handlers(session: Session, client: Anthropic, model: str) -> dict:
    return {
        "parse_from_text":       lambda **_: _handle_parse(session, client, model),
        "split_article":         lambda **kw: _handle_split(session, kw.get("max_chars", CHUNK_MAX_CHARS)),
        "parse_chunk":           lambda **kw: _handle_parse_chunk(session, client, model, kw["chunk_id"]),
        "merge_chunks":          lambda **_: _handle_merge(session),
        "reconcile_boundaries":  lambda **_: _handle_reconcile(session, client, model),
        "expand": lambda **kw: _handle_expand(
            session, client, model, kw["node_id"], kw.get("hint", "")
        ),
    }


# ── parse_from_text ───────────────────────────────────────────────────────────

def _handle_parse(session: Session, client: Anthropic, model: str) -> dict:
    response = client.messages.create(
        model=model,
        max_tokens=8192,
        system=_PARSE_SYSTEM,
        messages=[{
            "role": "user",
            "content": (
                f"Parse this text into a DocumentTree.\n"
                f"Total text length: {len(session.article_text)} characters.\n\n"
                f"{session.article_text}"
            ),
        }],
    )
    raw = response.content[0].text
    try:
        data = _extract_json(raw)
    except ValueError as exc:
        raise ValueError(
            f"JSON extraction failed: {exc}. "
            f"LLM raw response (first 500 chars): {raw[:500]!r}"
        ) from exc
    try:
        tree = _build_tree(data)
    except Exception as exc:
        raise ValueError(
            f"Tree build failed: {exc}. "
            f"Parsed JSON keys: {list(data.get('nodes', {}).keys())[:10]}"
        ) from exc
    session.tree = tree
    return {
        "status": "ok",
        "node_count": len(tree.nodes),
        "outline": tree.get_outline(),
    }


# ── split_article ─────────────────────────────────────────────────────────────

def _handle_split(session: Session, max_chars: int) -> dict:
    spans = _split_text(session.article_text, max_chars)
    session.chunks = []
    session.chunk_trees = {}
    for i, (start, end) in enumerate(spans):
        cid = f"chunk_{i}"
        preview = session.article_text[start:start + 80].replace("\n", " ")
        session.chunks.append({
            "chunk_id": cid,
            "index": i,
            "offset": start,
            "length": end - start,
            "preview": preview,
        })
    return {
        "status": "ok",
        "chunk_count": len(session.chunks),
        "chunks": [
            {"chunk_id": c["chunk_id"], "offset": c["offset"],
             "length": c["length"], "preview": c["preview"]}
            for c in session.chunks
        ],
    }


def _split_text(text: str, max_chars: int) -> list[tuple[int, int]]:
    """Split text at markdown headers or paragraph breaks, respecting max_chars."""
    # Collect candidate split points: markdown headers first, then \n\n
    header_positions = [m.start() for m in re.finditer(r'(?m)^#{1,3} ', text)]
    if header_positions:
        split_points = header_positions
    else:
        split_points = [m.start() for m in re.finditer(r'\n\n+', text)]

    # Build raw segments between split points
    boundaries = sorted({0, *split_points, len(text)})
    raw_segs: list[tuple[int, int]] = []
    for i in range(len(boundaries) - 1):
        s, e = boundaries[i], boundaries[i + 1]
        if e > s:
            raw_segs.append((s, e))

    if not raw_segs:
        return [(0, len(text))]

    # Merge consecutive tiny segments and split segments that exceed max_chars
    chunks: list[tuple[int, int]] = []
    cur_start, cur_end = raw_segs[0]

    for seg_start, seg_end in raw_segs[1:]:
        prospective_len = seg_end - cur_start
        if prospective_len <= max_chars:
            cur_end = seg_end          # merge into current chunk
        else:
            chunks.append((cur_start, cur_end))
            cur_start, cur_end = seg_start, seg_end

    chunks.append((cur_start, cur_end))

    # Safety: hard-split any chunk that still exceeds max_chars
    final: list[tuple[int, int]] = []
    for s, e in chunks:
        while e - s > max_chars:
            final.append((s, s + max_chars))
            s += max_chars
        final.append((s, e))

    return final


# ── parse_chunk ───────────────────────────────────────────────────────────────

def _handle_parse_chunk(session: Session, client: Anthropic, model: str,
                         chunk_id: str) -> dict:
    chunk = next((c for c in session.chunks if c["chunk_id"] == chunk_id), None)
    if chunk is None:
        return {"error": f"Chunk '{chunk_id}' not found. Call split_article first."}

    offset = chunk["offset"]
    chunk_text = session.article_text[offset: offset + chunk["length"]]
    chunk_len = len(chunk_text)

    response = client.messages.create(
        model=model,
        max_tokens=8192,
        system=_PARSE_SYSTEM,
        messages=[{
            "role": "user",
            "content": (
                f"Parse this text chunk into a DocumentTree.\n"
                f"Chunk {chunk['index'] + 1} of article. "
                f"Text length: {chunk_len} characters.\n"
                f"Treat char positions as starting at 0 (the system will offset them by "
                f"{offset} automatically).\n"
                f"Root node char_span MUST be [0, {chunk_len}].\n\n"
                f"{chunk_text}"
            ),
        }],
    )
    raw = response.content[0].text
    try:
        data = _extract_json(raw)
    except ValueError as exc:
        raise ValueError(
            f"parse_chunk JSON failed for '{chunk_id}': {exc}. "
            f"LLM raw (first 400 chars): {raw[:400]!r}"
        ) from exc

    # Offset all char_spans by chunk offset
    for ndata in data["nodes"].values():
        s, e = ndata["char_span"]
        ndata["char_span"] = [s + offset, e + offset]

    try:
        tree = _build_tree(data)
    except Exception as exc:
        raise ValueError(f"parse_chunk tree build failed for '{chunk_id}': {exc}") from exc

    session.chunk_trees[chunk_id] = tree
    return {
        "status": "ok",
        "chunk_id": chunk_id,
        "node_count": len(tree.nodes),
        "root_span": list(tree.nodes[tree.root_id].char_span),
    }


# ── merge_chunks ──────────────────────────────────────────────────────────────

def _handle_merge(session: Session) -> dict:
    if not session.chunks:
        return {"error": "No chunks found. Call split_article first."}

    missing = [c["chunk_id"] for c in session.chunks
               if c["chunk_id"] not in session.chunk_trees]
    if missing:
        return {"error": f"Chunks not yet parsed: {missing}. Call parse_chunk for each."}

    article_len = len(session.article_text)
    article_root_id = "n_article_root"

    all_nodes: dict[str, DocumentNode] = {}
    chunk_root_ids: list[str] = []

    for i, chunk in enumerate(sorted(session.chunks, key=lambda c: c["index"])):
        cid = chunk["chunk_id"]
        ctree = session.chunk_trees[cid]
        prefix = f"c{i}_"

        # Rename all node IDs in this chunk tree to avoid conflicts
        id_map = {nid: f"{prefix}{nid}" for nid in ctree.nodes}
        new_root_id = id_map[ctree.root_id]
        chunk_root_ids.append(new_root_id)

        for old_id, node in ctree.nodes.items():
            new_id = id_map[old_id]
            # Root of this chunk becomes a child of the article root
            parent = article_root_id if old_id == ctree.root_id else id_map.get(node.parent_id, node.parent_id)
            all_nodes[new_id] = DocumentNode(
                node_id=new_id,
                level=node.level,
                description=node.description,
                content=node.content,
                char_span=node.char_span,
                parent_id=parent,
                children_ids=[id_map[c] for c in node.children_ids],
                is_expanded=node.is_expanded,
            )

    # Build description for article root from first few chunk root descriptions
    root_descs = [all_nodes[rid].description for rid in chunk_root_ids[:3]]
    article_desc = "Full article. " + " | ".join(root_descs)[:200]

    all_nodes[article_root_id] = DocumentNode(
        node_id=article_root_id,
        level="article",
        description=article_desc,
        content=None,
        char_span=(0, article_len),
        parent_id=None,
        children_ids=chunk_root_ids,
        is_expanded=True,
    )

    session.tree = DocumentTree(root_id=article_root_id, nodes=all_nodes)
    return {
        "status": "ok",
        "total_nodes": len(all_nodes),
        "chunks_merged": len(session.chunks),
        "outline": session.tree.get_outline(),
    }


# ── reconcile_boundaries ──────────────────────────────────────────────────────

_RECONCILE_SYSTEM = """\
You are a document structure reconciler. You are given nodes at the boundary between two
adjacent text chunks. Your job is to detect whether any pair of adjacent nodes was
accidentally split by the chunk boundary and should logically be one structural unit.

A pair should be merged if:
- They continue the same argument, narrative, or topic without a clear section break
- The first node ends mid-thought and the second node starts as a direct continuation
- They would naturally sit under one section heading

A pair should NOT be merged if:
- They represent clearly distinct topics or sections
- There is a natural topic shift between them

Output a JSON object:
{
  "merge_pairs": [["<last_node_id_of_chunk_i>", "<first_node_id_of_chunk_i+1>"], ...],
  "descriptions": {"<new_combined_node_id>": "<1 topic sentence + 1-2 logic structure sentences>"}
}

If no merging is needed, output: {"merge_pairs": [], "descriptions": {}}
Output ONLY the JSON. No commentary.
"""


def _handle_reconcile(session: Session, client: Anthropic, model: str) -> dict:
    """
    For each adjacent chunk pair, inspect boundary nodes and use LLM to decide
    whether any should be merged. If so, insert a new structural parent node
    that wraps the two halves without disturbing their internal subtrees.
    """
    if session.tree is None:
        return {"error": "No tree loaded. Call merge_chunks first."}
    if len(session.chunks) < 2:
        return {"status": "skipped", "reason": "Only one chunk, no boundaries to reconcile."}

    tree = session.tree
    article_root = tree.nodes.get("n_article_root")
    if article_root is None:
        return {"status": "skipped", "reason": "No article root found (not a chunked tree)."}

    # chunk root IDs are the direct children of the article root, in order
    chunk_root_ids = article_root.children_ids  # already in chunk order from _handle_merge

    merges_done: list[dict] = []

    # Process each adjacent boundary
    for boundary_idx in range(len(chunk_root_ids) - 1):
        left_chunk_root_id  = chunk_root_ids[boundary_idx]
        right_chunk_root_id = chunk_root_ids[boundary_idx + 1]

        left_root  = tree.nodes[left_chunk_root_id]
        right_root = tree.nodes[right_chunk_root_id]

        # Get the last 2 children of the left chunk root and first 2 of the right chunk root
        left_candidates  = left_root.children_ids[-2:] if left_root.children_ids else [left_chunk_root_id]
        right_candidates = right_root.children_ids[:2]  if right_root.children_ids else [right_chunk_root_id]

        # Build prompt context
        def _node_summary(nid: str) -> str:
            n = tree.nodes.get(nid)
            if n is None:
                return f"  - [{nid}]: (not found)"
            return f'  - [{nid}] (level={n.level}, span={list(n.char_span)}): "{n.description}"'

        boundary_context = (
            f"Boundary {boundary_idx + 1}: between chunk {boundary_idx} and chunk {boundary_idx + 1}\n\n"
            f"Last nodes of chunk {boundary_idx}:\n"
            + "\n".join(_node_summary(nid) for nid in left_candidates)
            + f"\n\nFirst nodes of chunk {boundary_idx + 1}:\n"
            + "\n".join(_node_summary(nid) for nid in right_candidates)
        )

        response = client.messages.create(
            model=model,
            max_tokens=512,
            system=_RECONCILE_SYSTEM,
            messages=[{"role": "user", "content": boundary_context}],
        )
        raw = response.content[0].text
        try:
            decision = _extract_json(raw)
        except ValueError as exc:
            # Non-fatal: skip this boundary if LLM output is unparseable
            merges_done.append({"boundary": boundary_idx, "skipped": True, "reason": str(exc)})
            continue

        for pair in decision.get("merge_pairs", []):
            if len(pair) != 2:
                continue
            left_id, right_id = pair
            if left_id not in tree.nodes or right_id not in tree.nodes:
                continue

            left_node  = tree.nodes[left_id]
            right_node = tree.nodes[right_id]

            # Create a new bridging parent node
            new_id = f"bridge_{boundary_idx}_{left_id}_{right_id}"
            new_desc = decision.get("descriptions", {}).get(new_id, "")
            if not new_desc:
                new_desc = f"{left_node.description} [continues] {right_node.description}"
            new_desc = new_desc[:300]

            # Capture original parent IDs BEFORE modifying anything
            orig_left_parent_id  = left_node.parent_id
            orig_right_parent_id = right_node.parent_id

            new_node = DocumentNode(
                node_id=new_id,
                level=left_node.level,  # inherit level from the left half
                description=new_desc,
                content=None,
                char_span=(left_node.char_span[0], right_node.char_span[1]),
                parent_id=orig_left_parent_id,
                children_ids=[left_id, right_id],
                is_expanded=True,
            )
            tree.nodes[new_id] = new_node

            # Re-point left and right nodes to the new bridge
            left_node.parent_id  = new_id
            right_node.parent_id = new_id

            # In left_node's original parent: replace left_id with new_id
            if orig_left_parent_id and orig_left_parent_id in tree.nodes:
                old_left_parent = tree.nodes[orig_left_parent_id]
                if left_id in old_left_parent.children_ids:
                    idx = old_left_parent.children_ids.index(left_id)
                    old_left_parent.children_ids[idx] = new_id

            # In right_node's original parent: remove right_id
            # (right_node is now a child of new_id instead)
            if orig_right_parent_id and orig_right_parent_id in tree.nodes:
                old_right_parent = tree.nodes[orig_right_parent_id]
                if right_id in old_right_parent.children_ids:
                    old_right_parent.children_ids.remove(right_id)

            merges_done.append({
                "boundary": boundary_idx,
                "merged": [left_id, right_id],
                "new_node": new_id,
            })

    return {
        "status": "ok",
        "boundaries_checked": len(chunk_root_ids) - 1,
        "merges": merges_done,
        "total_nodes": len(tree.nodes),
    }


# ── expand ────────────────────────────────────────────────────────────────────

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
    segment_len = end - start

    response = client.messages.create(
        model=model,
        max_tokens=4096,
        system=_PARSE_SYSTEM,
        messages=[{
            "role": "user",
            "content": (
                f"Expand the following text segment into finer-grained sub-nodes.{hint_line}\n"
                f"Parent node description: {node.description}\n"
                f"Parent node level: {node.level}\n\n"
                f"IMPORTANT span rule: treat the segment below as starting at position 0. "
                f"Your root node's char_span MUST be [0, {segment_len}], and children must "
                f"cover it exactly end-to-end with no gaps or overlaps. "
                f"The system will add the offset {start} automatically.\n\n"
                f"Text to expand ({segment_len} chars):\n{text_segment}"
            ),
        }],
    )
    raw = response.content[0].text
    try:
        data = _extract_json(raw)
    except ValueError as exc:
        raise ValueError(
            f"expand JSON extraction failed for node '{node_id}': {exc}. "
            f"LLM raw response (first 400 chars): {raw[:400]!r}"
        ) from exc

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


# ── Helpers ───────────────────────────────────────────────────────────────────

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
