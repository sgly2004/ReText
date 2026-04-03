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
