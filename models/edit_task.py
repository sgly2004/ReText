from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class EditStatus(Enum):
    PENDING = "pending"
    LOCALIZED = "localized"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    FAILED = "failed"


@dataclass
class EditTask:
    task_id: str
    description: str
    granularity: str
    ops_hint: str
    status: EditStatus = EditStatus.PENDING
    target_nodes: list[str] = field(default_factory=list)
    commit_hash: Optional[str] = None
    blocked_by: list[str] = field(default_factory=list)
