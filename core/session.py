from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from models.document_tree import DocumentTree


@dataclass
class Session:
    article_text: str
    workdir: Path
    tree: Optional[DocumentTree] = None
    # Chunked-parsing state (populated by split_article, consumed by merge_chunks)
    chunks: list[dict] = field(default_factory=list)
    chunk_trees: dict[str, DocumentTree] = field(default_factory=dict)
