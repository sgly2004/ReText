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
