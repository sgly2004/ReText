from __future__ import annotations

from anthropic import Anthropic

from core.session import Session
from core.state_machine import State
from tools import git_ops, task_ops, tree_expand, tree_read, tree_write
import prompts.execute as _execute
import prompts.localize as _localize
import prompts.parse as _parse
import prompts.plan as _plan

# Each entry: (system_prompt_str, tool_schema_list)
PHASE_CONFIGS: dict[State, tuple[str, list[dict]]] = {
    State.PARSE: (
        _parse.PARSE,
        [*tree_expand.TOOLS],
    ),
    State.PLAN: (
        _plan.PLAN,
        [*tree_read.TOOLS, *task_ops.TOOLS],
    ),
    State.LOCALIZE: (
        _localize.LOCALIZE,
        [*tree_read.TOOLS, *tree_expand.TOOLS, *task_ops.TOOLS],
    ),
    State.EXECUTE: (
        _execute.EXECUTE,
        [*tree_read.TOOLS, *tree_write.TOOLS, *git_ops.TOOLS, *task_ops.TOOLS],
    ),
}


def make_all_handlers(
    session: Session,
    task_manager: task_ops.TaskManager,
    client: Anthropic,
    model: str,
) -> dict:
    """Return the full merged handler dict for all tools."""
    return {
        **tree_read.make_handlers(session),
        **tree_expand.make_handlers(session, client, model),
        **tree_write.make_handlers(session),
        **task_ops.make_handlers(task_manager),
        **git_ops.make_handlers(session),
    }
