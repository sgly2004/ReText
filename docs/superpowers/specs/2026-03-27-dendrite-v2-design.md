# Dendrite-v2 系统设计文档

> 状态：待用户审阅

---

## 背景与目标

毕设课题：「基于 Agentic 强化学习的写作智能体的设计与实现」

核心转变：从"生成（generation）"范式 → "多轮可控修改（revision）"范式。

现有方法的三个问题：
- **定位困难**：仅限于段落内重写，无法在篇章级定位修改位置
- **信息丢失**：整段重写导致修改范围扩大，结构信息丢失
- **错误重复**：无法利用历史反馈，相同偏差在多轮修改中持续出现

Dendrite-v2 的目标：一个 agent-based（非 pipeline）的修改系统，以 LLM tool use 驱动，支持精确定位、最小范围修改、每个修改任务独立可撤回。

---

## 关键设计决策

| 问题 | 决策 |
|------|------|
| 输入格式 | 纯文本 + Markdown 都支持 |
| 树解析方式 | LLM 解析（一次 call，非独立模块） |
| 树粒度 | 动态、无限层级（article > section > subsection > paragraph > union > ...）|
| 粒度扩展 | 懒加载：仅在修改粒度需要时调用 expand，避免 token 浪费 |
| 原子操作集 | delete / insert / move / split / merge（无 replace：可拆到更小粒度）|
| 构建操作 | expand(node_id, target_level)：懒加载展开，独立于修改操作 |
| 多轮修改 | v2 不做，v3 再支持历史学习 |
| 独立撤回机制 | git commit per task（`git revert <hash>` 撤回单任务）|
| 驱动方式 | 方案 B：Lead Agent 持有状态机，兼任 evaluate/refine 角色 |
| 交互协议 | request-response：每阶段完成后 emit_request，等待 accepted（全自动时默认 accept）|
| 交互形态 | 简单 Web UI 或 REPL |

---

## 第一节：整体架构与数据流（已确认）

### 分层结构

```
main.py                   ← 入口，只管 I/O
core/agent.py             ← 唯一的 agent loop 实现
core/state_machine.py     ← State enum + valid transitions
core/session.py           ← 共享上下文对象
prompts/*.py              ← 纯字符串，每阶段一个
tools/*.py                ← 按类别，每类一个文件
models/*.py               ← 纯 dataclass，无逻辑
```

### 数据流

```
入口 (main.py)
  └─ Lead Agent Loop
       ├─ transition(PARSE)   → agent_loop(PARSE_PROMPT,   [tree_expand])
       ├─ transition(PLAN)    → agent_loop(PLAN_PROMPT,    [tree_read, task_ops])
       ├─ transition(LOCALIZE)→ agent_loop(LOCALIZE_PROMPT,[tree_read, tree_expand])
       └─ transition(EXECUTE) → agent_loop(EXECUTE_PROMPT, [tree_read, tree_write, git_ops, task_ops])
```

所有阶段共用同一个 `agent_loop(prompt, tools, handlers, messages)` 函数，差别仅在 prompt 和 tools。

### 三个核心约束

1. `agent_loop` 只有一个实现，无独立的 parser/planner/localizer/editor 类
2. `Session` 持有内存状态（article_text / tree）；EditTask 由 `task_ops` 文件持久化，不在 Session 中
3. Lead agent 拿到每个 sub-loop 的**摘要**（非原始 messages），context 不随阶段数量膨胀

---

## 第二节：DocumentTree 与节点数据模型（已确认）

### 节点结构

```python
# models/document_node.py — 纯 dataclass，无方法
@dataclass
class DocumentNode:
    node_id:      str                  # "n_a3f2c1"
    level:        str                  # 自由字符串：article/section/subsection/paragraph/union/...
    description:  str                  # 主题 + 逻辑结构（≤3句，见下）
    content:      Optional[str]        # 叶节点的完整原文；结构节点为 None
    char_span:    tuple[int, int]      # 在 article_text 中的 [start, end)
    parent_id:    Optional[str]
    children_ids: list[str]
    is_expanded:  bool = False         # 是否已被 expand 展开过
```

### description 规范（核心约束）

**格式**：1句主题 + 1-2句内部逻辑结构，总计不超过3句。  
**目的**：让 LLM 在不加载 content 的情况下，判断该节点是否值得进入，并预判展开后的子结构。

**不同文本类型的逻辑描述方式（具体问题具体分析，不套模板）：**

| 文本类型 | 逻辑结构描述方式 | 示例 description |
|----------|-----------------|-----------------|
| 论证 | 引起（质疑/提问/铺垫）→ 观点 → 证明（例子/引用/解释） | "论证现有方法无法处理修改任务。先质疑"再生成"的可行性，再列举三类失败场景，最后引出定位与保留两个核心操作的必要性。" |
| 说明 | 定义 → 起源/发展/分类 → 特点 | "说明写作智能体的发展脉络。从规则模板到统计模型再到预训练大模型，重点说明规划-生成范式的成熟与局限。" |
| 叙述 | 大背景（起）→ 发展（承）→ 突发状况（转）→ 解决（合） | "叙述第一轮评审的处理过程。背景是三位审稿人意见分歧，发展为作者逐条回应，转折在于主编追加了新问题，最终通过补充实验解决。" |
| 叶节点（paragraph/union）| content 前50字 + 逻辑角色标注 | "近年来，语言模型与智能体框架的结合产生...（共218字，作用：提出问题背景，引出下文的对比分析）" |

**关于粒度的处理**：description 描述的是"这个节点内部有哪些逻辑单元、如何衔接"，自然暗示了下一层的粒度，但不要求与实际子节点一一对应——expand 时 LLM 会以 description 为参考重新解析。

### 树结构

```python
# models/document_tree.py — 容器 + 无副作用遍历，无 LLM 调用
@dataclass
class DocumentTree:
    root_id: str
    nodes:   dict[str, DocumentNode]

    def get_node(self, node_id: str) -> Optional[DocumentNode]: ...
    def get_outline(self) -> list[dict]:   # 返回 id/level/description/depth，不含 content
    def to_json(self) -> str: ...

    @classmethod
    def from_json(cls, s: str) -> DocumentTree: ...
```

### 层级示例

```
article  （"论文整体：论证写作智能体需要从生成转向修改。先梳理现有范式的局限，再定义修改任务，最后提出系统方案。"）
  └─ section  （"第一章：说明写作智能体的研究现状与生成范式的边界。从历史沿革到代表工作，最后点出'从1到更好'的空白。"）
       └─ subsection  （"1.2：说明写作智能体的代表工作。列举TreeWriter/Storm/DON，归纳规划-生成范式，最后指出其共同局限。"）
            ├─ paragraph  （"近年来，语言模型与...（218字，作用：引出写作智能体的研究热潮）"）
            └─ paragraph  （"TreeWriter是其中...（156字，作用：具体说明代表工作的设计逻辑）"）
```

level 是**自由字符串**，不是枚举。LLM 在解析和 expand 时自行命名，系统不做限制。

### 两类操作的分界

| 操作 | 类型 | 所在文件 | 触发时机 |
|------|------|----------|----------|
| `expand(node_id, hint)` | 构建：向下展开为子节点 | `tools/tree_expand.py` | LOCALIZE 阶段，当前粒度不够细时 |
| `delete/insert/move/split/merge` | 修改：改变内容或结构 | `tools/tree_write.py` | EXECUTE 阶段 |

## 第三节：Agent Loop + 状态机 + Agent 特性选择（已确认）

### Agent 特性决策

| 机制 | 来源 | 是否采用 | 理由 |
|------|------|---------|------|
| `run_subagent` | AgentRef s04 | ✅ | Lead 给每个阶段 spawn subagent，结果以摘要返回，context 隔离 |
| `TaskManager`（文件持久化） | AgentRef s07 | ✅ | EditTask 列表持久化到 `.tasks/`，支持 blockedBy 依赖 |
| `microcompact + auto_compact` | AgentRef s06 | ✅ | Lead loop 运行全程，防止 context 膨胀 |
| `plan_approval` 协议 | AgentRef s10 | ✅ 简化为 Gate | 每阶段完成后 emit_request，等待 accepted/rejected |
| `TodoManager` | AgentRef s03 | ❌ | TaskManager 已覆盖，不重复 |
| `MessageBus + Inbox` | AgentRef s09 | ❌ | Subagent 同步调用，Session 即共享白板，无需消息总线 |
| `BackgroundManager` | AgentRef s08 | ❌ | 阶段顺序执行，无并行任务 |
| `TeammateManager` | AgentRef s09/s11 | ❌ | Subagent 用完即清理，不需要持久化 teammate |
| `SkillLoader` | AgentRef s05 | ❌ | Prompt 静态定义，无运行时技能加载需求 |

### Agent Loop（唯一实现）

```python
# core/agent.py
def agent_loop(
    prompt:     str,
    tools:      list[dict],
    handlers:   dict,            # tool name → callable（闭包绑定 Session）
    messages:   list[dict],
    max_rounds: int = 30,
) -> str:
    # 每轮前：microcompact + auto_compact
    # 标准 tool-use loop
    # stop_reason != "tool_use" 时返回最终文本
```

### Session（共享白板，无需 MessageBus）

```python
# core/session.py
@dataclass
class Session:
    article_text: str
    workdir:      Path
    tree:         Optional[DocumentTree] = None
```

`article_text` 和 `tree` 是最高频的读写状态，必须保持同步。状态机（State）由 `state_machine.py` 单独管理，EditTask 由 `task_ops.py` 文件持久化管理，两者均不放入 Session，避免重复。

所有 tool handler 以闭包形式绑定 Session，直接读写。Subagent 通过 handler 操作 Session，无需消息传递。

### Request-Response Gate

```python
# core/gate.py
class Gate:
    def __init__(self, auto_accept: bool = True): ...

    def emit_request(self, phase: str, summary: str) -> tuple[bool, str]:
        """全自动：立即返回 (True, "")
           手动：打印摘要，阻塞等待人类输入，返回 (accepted, feedback)"""
```

### 状态机

```python
# core/state_machine.py
class State(Enum):
    IDLE     = auto()
    PARSE    = auto()     # article_text → DocumentTree
    PLAN     = auto()     # revision_request → EditTask 列表
    LOCALIZE = auto()     # 每个 task → 精确 target_nodes（含 lazy expand）
    EXECUTE  = auto()     # 原子操作 + git commit per task

VALID_TRANSITIONS = {
    IDLE:     {PARSE},
    PARSE:    {PLAN, IDLE},
    PLAN:     {LOCALIZE, IDLE},
    LOCALIZE: {EXECUTE, PLAN},   # 可回退：Lead 判断任务拆分不合理
    EXECUTE:  {LOCALIZE, IDLE},  # 可回退：执行失败，重新定位
}
```

### 各阶段配置（数据，非类）

```python
# core/phase_configs.py
PHASE_CONFIGS = {
    State.PARSE:    (prompts.PARSE,    [tree_expand.TOOLS]),
    State.PLAN:     (prompts.PLAN,     [tree_read.TOOLS, task_ops.TOOLS]),
    State.LOCALIZE: (prompts.LOCALIZE, [tree_read.TOOLS, tree_expand.TOOLS]),
    State.EXECUTE:  (prompts.EXECUTE,  [tree_read.TOOLS, tree_write.TOOLS,
                                        git_ops.TOOLS, task_ops.TOOLS]),
}
```

## 第四节：Lead Agent + Request-Response 协议（已确认）

### Lead 的 Tool 集合

```
transition(target_state, task_id?)  → spawn subagent for that phase, return summary
emit_request(phase, summary)        → gate.emit_request()，阻塞等待 human（auto模式立即返回）
task_list()                         → 查看所有 EditTask 状态
task_update(id, status)             → 更新任务状态（LOCALIZE完成后标 "localized" 等）
```

### 一次完整 Session 的时序

```
Human: "引言太冗长，第三节结构混乱"
  │
  └─ Lead Loop 启动
       │
       ├─ transition(PARSE)
       │    └─ subagent: 解析文章 → DocumentTree → 写入 session.tree
       │    └─ 摘要: "解析完成，17个节点，4个section"
       │    └─ Lead evaluate: OK
       │
       ├─ emit_request("PARSE", summary)      ← Human 交互点①
       │
       ├─ transition(PLAN)
       │    └─ subagent: outline + 修改意见 → 创建 t_001/t_002/t_003
       │    └─ 摘要: "拆分为3个任务：..."
       │    └─ Lead evaluate: OK
       │
       ├─ emit_request("PLAN", summary)        ← Human 交互点②（可 reject + feedback → retry）
       │    Human: "不对，第三节不用重组" → rejected
       │    Lead: 带 feedback 重跑 transition(PLAN)
       │    emit_request("PLAN", summary) → accepted
       │
       ├─ [对每个 task 循环，Lead 内部不打断 Human]
       │    ├─ transition(LOCALIZE, task_id)
       │    │    └─ subagent: outline→meta→[expand]→精确 target_nodes
       │    ├─ transition(EXECUTE, task_id)
       │    │    └─ subagent: content→原子操作→git_commit
       │    └─ Lead evaluate: 检查 commit，必要时 retry
       │
       └─ emit_request("EXECUTE", final_summary)  ← Human 交互点③
            └─ Human: accepted → 返回修改后文章
```

### 关键约束

- **人类交互点只有3个**：PARSE完、PLAN完、全部EXECUTE完；LOCALIZE↔EXECUTE之间不打断
- **Lead 先 evaluate，再 emit_request**：Lead 自己审查摘要，不对直接 retry，不消耗人类注意力
- **reject + feedback 触发 retry**：Lead 将 feedback 注入下一次 subagent 的初始 message
- **全自动模式**：Gate.auto_accept=True，所有 emit_request 立即返回 accepted，无人类干预

## 第五节：Tools 组织（已确认）

### 文件结构与职责

```
tools/
├── tree_read.py      # 只读，渐进加载（PLAN / LOCALIZE 阶段）
├── tree_write.py     # 修改原子操作（EXECUTE 阶段）
├── tree_expand.py    # 构建操作，含初始解析（PARSE / LOCALIZE 阶段）
├── task_ops.py       # EditTask CRUD，持久化到 .tasks/（PLAN~EXECUTE）
└── git_ops.py        # commit / revert / log（EXECUTE 阶段）
```

每个文件对外暴露：`TOOLS`（schema list）+ `make_handlers(session)`（闭包）。

### tree_read.py

```
get_tree_outline()           → id/level/description/depth，不含 content
get_node_meta(node_id)       → parent/children/siblings，不含 content
get_node_content(node_id)    → 叶节点完整原文（按需调用，最后一步）
```

### tree_expand.py

```
parse_from_text()                   → 从 session.article_text 构建初始 DocumentTree
                                       （PARSE 阶段专用，一次 LLM call）
expand(node_id, hint?)              → LLM 将已有节点解析为子节点（LOCALIZE 阶段）
                                       hint: 可选粒度提示，如 "sentence level"
```

`parse_from_text` 是初始解析工具，`expand` 是懒加载工具，二者均写入 `session.tree`。

### tree_write.py

```
delete(node_id)
insert(parent_id, position, content, description)
move(node_id, new_parent_id, position)
split(node_id, split_at)            → 在字符位置拆分为两个兄弟节点
merge(node_ids)                     → 合并相邻节点（顺序必须连续）
```

**char_span 一致性约束**：所有写操作执行后，立即同步更新 `session.article_text` 和所有受影响节点的 `char_span`。这是树与文本一致性的核心保证。

### task_ops.py

```
task_create(description, granularity, ops_hint, target_nodes?)
task_update(task_id, status, target_nodes?, commit_hash?)
task_list()
task_get(task_id)
```

持久化到 `.tasks/task_*.json`，格式参照 AgentReference s07，支持 `blockedBy` 依赖链。

### git_ops.py

```
git_commit(task_id, description)    → stage all + commit "[task_id] description"
git_revert(task_id)                 → 按 task_id 搜索 log，git revert <hash>
git_log()                           → 最近20条 commit
```

### Handler 绑定模式

```python
# 纯数据操作的 handler：只需要 session
def make_handlers(session: Session) -> dict:
    return {
        "get_tree_outline": lambda **_: handle_outline(session.tree),
        "get_node_content": lambda **kw: handle_content(session.tree, kw["node_id"]),
        ...
    }

# 需要发起 LLM call 的 handler（parse_from_text / expand）：额外需要 client + model
# tree_expand.make_handlers(session, client, model)
def make_handlers(session: Session, client, model: str) -> dict:
    return {
        "parse_from_text": lambda **_:    handle_parse(session, client, model),
        "expand":          lambda **kw:   handle_expand(session, client, model, kw["node_id"], kw.get("hint")),
    }

# agent_loop 调用时合并所有 handler
handlers = {
    **tree_read.make_handlers(session),
    **tree_expand.make_handlers(session, client, model),   # 需要 LLM
    **tree_write.make_handlers(session),
    **task_ops.make_handlers(session),
    **git_ops.make_handlers(session),
}
```

**只有 `tree_expand.py` 的 handler 需要 LLM client**：`parse_from_text` 和 `expand` 本质上是子 LLM call，负责将文本 → 结构化子节点写回 Session。其他所有工具均为纯数据操作，无 LLM 依赖。

---

## 第六节：完整文件布局与 Prompt 职责（已确认）

### 完整文件树

```
Dendrite-v2/
├── models/                          # 纯 dataclass，无业务逻辑，无 LLM 调用
│   ├── document_node.py             # DocumentNode
│   ├── document_tree.py             # DocumentTree（容器 + 无副作用遍历）
│   └── edit_task.py                 # EditTask + EditStatus enum
│
├── tools/                           # 每类一个文件，对外暴露 TOOLS + make_handlers()
│   ├── tree_read.py                 # 只读渐进加载
│   ├── tree_write.py                # 修改原子操作
│   ├── tree_expand.py               # 构建：parse_from_text + expand
│   ├── task_ops.py                  # EditTask CRUD（持久化到 .tasks/）
│   └── git_ops.py                   # commit / revert / log
│
├── core/                            # 通用机制，不含任何业务逻辑
│   ├── agent.py                     # agent_loop(prompt, tools, handlers, messages) → str
│   ├── state_machine.py             # State enum + VALID_TRANSITIONS
│   ├── session.py                   # Session（article_text + tree，不含 task 存储）
│   ├── gate.py                      # Gate（request-response，auto/manual 两种模式）
│   └── phase_configs.py             # PHASE_CONFIGS dict（state → prompt + tools）
│
├── prompts/                         # 纯字符串，无逻辑
│   ├── lead.py
│   ├── parse.py
│   ├── plan.py
│   ├── localize.py
│   └── execute.py
│
├── .tasks/                          # 持久化 EditTask（task_*.json，运行时生成）
├── .transcripts/                    # 压缩前的 message 历史（运行时生成）
│
├── main.py                          # REPL / Web 入口
└── requirements.txt
```

### Session 的职责边界

`Session` 只持有运行时需要频繁读写的**内存状态**：

```python
@dataclass
class Session:
    article_text: str                  # 当前文章文本（写操作后同步更新）
    tree: Optional[DocumentTree]       # 当前文档树（parse/expand 后写入）
    workdir: Path                      # 工作目录（git 操作使用）
```

**EditTask 不在 Session 里**：由 `task_ops.py` 的 `TaskManager` 通过文件持久化管理（`.tasks/*.json`），读写均通过 `task_ops` 的 tool 接口完成。这样 Lead 和所有 subagent 都能通过 `task_list()` 看到统一的任务状态。

### Prompt 职责

| 文件 | 核心职责 |
|------|---------|
| `prompts/lead.py` | Orchestrator + evaluator 角色定义；`transition`/`emit_request`/`task_list` 使用规则；何时 retry、何时 reject |
| `prompts/parse.py` | 调用 `parse_from_text()` 构建树；description 生成规范（主题+逻辑，≤3句） |
| `prompts/plan.py` | 读 outline + 修改意见；拆 EditTask；granularity / ops_hint 填写规则 |
| `prompts/localize.py` | outline→meta→[expand]→精确 target_nodes；何时需要调用 expand |
| `prompts/execute.py` | 读 target_nodes → get_node_content → 选原子操作 → git_commit → task_update |
