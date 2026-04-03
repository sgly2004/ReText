---
name: Dendrite-v2：修改 Agent 系统设计（修订版）
overview: 将 Dendrite-v2 设计为状态机驱动的修改 agent：静态数据结构与动态逻辑分离，tools 按类别拆分为独立文件，core agent loop 抽成单一可复用模块，planner/localizer/editor 通过不同 prompt 组合复用 core。
todos:
  - id: impl-models
    content: 实现 models/（document_node.py、document_tree.py、edit_task.py）——纯数据结构
    status: pending
  - id: impl-tools
    content: 实现 tools/（tree_read.py、tree_write.py、task_ops.py、git_ops.py）
    status: pending
  - id: impl-core
    content: 实现 core/agent.py 通用 agent loop 和 core/state_machine.py 状态机
    status: pending
  - id: impl-agents-prompts
    content: 实现 agents/（planner、localizer、editor）和 prompts/ 对应提示词
    status: pending
  - id: impl-parser
    content: 实现 parsers/tree_parser.py（文本 → DocumentTree）
    status: pending
  - id: impl-main
    content: 实现 main.py REPL 入口，状态机驱动主流程
    status: pending
isProject: false
---

# Dendrite-v2：修改 Agent 系统设计（修订版）

## 文件结构

```
Dendrite-v2/
├── models/                  # 纯数据结构（dataclass，无业务逻辑）
│   ├── document_node.py     # DocumentNode dataclass
│   ├── document_tree.py     # DocumentTree（容器 + 遍历，无 LLM 调用）
│   └── edit_task.py         # EditTask dataclass
│
├── tools/                   # 每类操作一个文件（schema + handler）
│   ├── tree_read.py         # 只读工具：get_tree_outline / get_node_meta / get_node_content
│   ├── tree_write.py        # 写入工具：insert / delete / replace / move / split / merge
│   ├── task_ops.py          # 任务管理工具：create_task / update_task / list_tasks
│   └── git_ops.py           # git 工具：commit / revert / log
│
├── core/
│   ├── agent.py             # 通用 agent loop（tool-use loop + dispatch，与业务无关）
│   └── state_machine.py     # 状态机定义：states + transitions
│
├── agents/                  # 对 core.Agent 的组合，只注入 prompt + tool 集合
│   ├── planner.py           # PlannerAgent = Agent(PLANNER_PROMPT, tree_read + task_ops)
│   ├── localizer.py         # LocalizerAgent = Agent(LOCALIZER_PROMPT, tree_read)
│   └── editor.py            # EditorAgent = Agent(EDITOR_PROMPT, tree_read + tree_write + git_ops)
│
├── parsers/
│   └── tree_parser.py       # 文本 → DocumentTree（单次 LLM call，非 agent）
│
├── prompts/                 # 纯 prompt 字符串文件
│   ├── planner.py
│   ├── localizer.py
│   └── editor.py
│
└── main.py                  # REPL 入口 + 状态机驱动主流程
```

---

## 状态机设计

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> PARSE : "收到文章 + 修改意见"
    PARSE --> PLAN : "DocumentTree 构建完成"
    PLAN --> LOCALIZE : "EditTask 列表生成完毕"
    LOCALIZE --> EXECUTE : "每个 task 定位到具体节点"
    EXECUTE --> IDLE : "所有 task commit 完成"
    EXECUTE --> LOCALIZE : "执行失败，重新定位"
    PLAN --> IDLE : "用户取消"
```



每个状态对应一个 Agent 配置（不同的 system prompt + tool 集合），由 `state_machine.py` 中的 lead agent 驱动状态转移。

---

## 节点渐进加载（关键设计）

读取树时，三层渐进：

```
1. get_tree_outline()
   → 返回树的骨架：node_id + level + description（无正文）
   
2. get_node_meta(node_id)
   → 返回单节点的结构信息：parent / children / siblings / word_count
   
3. get_node_content(node_id)
   → 返回该节点绑定的实际文本（仅在需要操作时才调用）
```

LLM 先读 outline 定位范围，再按需查询 content，避免一次性撑满 context window。

---

## Core Agent（可复用）

```python
# core/agent.py
class Agent:
    def __init__(self, system_prompt: str, tools: list[dict], handlers: dict):
        ...
    
    def run(self, messages: list) -> str:
        # 标准 tool-use loop（参照 AgentReference.py 的 agent_loop）
        # 不包含任何业务逻辑
        ...
```

各专用 agent 只是组合：

```python
# agents/planner.py
from core.agent import Agent
from tools import tree_read, task_ops
from prompts.planner import SYSTEM

def make_planner() -> Agent:
    return Agent(
        system_prompt=SYSTEM,
        tools=tree_read.TOOLS + task_ops.TOOLS,
        handlers={**tree_read.HANDLERS, **task_ops.HANDLERS},
    )
```

---

## 数据结构与逻辑分离示例

```python
# models/document_node.py — 纯数据，无方法
@dataclass
class DocumentNode:
    node_id: str
    level: Literal["article", "section", "paragraph", "sentence"]
    description: str           # 摘要描述（供 LLM 渐进加载时阅读）
    content: Optional[str]     # 实际文本（懒加载）
    char_span: tuple[int, int] # 在原文中的偏移
    parent_id: Optional[str]
    children_ids: list[str]

# models/document_tree.py — 容器 + 无副作用遍历
class DocumentTree:
    nodes: dict[str, DocumentNode]
    def get_node(self, node_id: str) -> DocumentNode: ...
    def get_outline(self) -> list[dict]: ...  # 仅返回 id + level + description
    def to_json(self) -> str: ...
    
# tools/tree_write.py — 所有修改逻辑在这里
def handle_replace_node(tree: DocumentTree, article_text: str,
                        node_id: str, new_content: str) -> tuple[DocumentTree, str]:
    # 修改 tree + 更新 article_text，返回新状态
    ...
```

---

## 独立撤回机制

同一分支，每 task 一个 commit：

```
[task-001] 删除引言第二段
[task-002] 压缩引言第一段最后一句  
[task-003] 移动方法论段落至第二节
```

撤回指定任务：`git revert <hash>`（git 自动生成逆操作 commit，不影响其他任务）。

---

## 复用 v1

- `[Dendrite/dendrite/models/plan_node.py](Dendrite/dendrite/models/plan_node.py)` → 参考 dataclass 设计改写为 `models/document_node.py`
- `[Dendrite-v2/Reference/AgentReference.py](Dendrite-v2/Reference/AgentReference.py)` → `core/agent.py` 的 tool-use loop 直接参照

