# Dendrite-v2 Brainstorming Notes

## 已知背景

- 毕设课题：「基于 Agentic 强化学习的写作智能体的设计与实现」
- 核心转变：从"生成（generation）"范式 → "多轮可控修改（revision）"范式
- 现有方法的三个问题：定位困难、信息丢失（整段重写）、错误重复（无法利用历史反馈）
- v1 的遗产：PlanTree（树结构建模）、AtomicOps（原子操作集）——v2 继承思路，重写实现

## 设计决策（已确认）

| 问题 | 决策 |
|------|------|
| 输入格式 | 纯文本 + Markdown 都支持 |
| 树解析方式 | LLM 解析（一次 call 生成树结构） |
| 树粒度 | 动态、无限层级（article > section > subsection > paragraph > union > ...）|
| 粒度扩展策略 | 懒加载：仅在修改粒度需要时才向下展开节点，避免 token 浪费 |
| 原子操作集 | delete / insert / move / split / merge（无 replace：始终可拆到更小粒度） |
| 多轮修改 | v2 不做；v3 再支持历史学习 |
| 独立撤回机制 | git commit per task（`git revert <hash>` 撤回单任务） |
| 驱动方式 | Lead Agent 驱动状态机，兼任 refine/evaluate 角色 |
| 交互形态 | 简单 Web UI 或 REPL |
| 阶段模型 | request-response 协议（全自动时默认 accepted，可开关手动确认）|

## 状态机阶段

```
IDLE → PARSE → PLAN → LOCALIZE → EXECUTE → IDLE
```

每个阶段完成后提交一个 request，等待 accepted 再进入下一阶段。  
全自动模式 = 默认全部 accepted。

## 架构约束（已确认）

- `models/`：纯数据结构（dataclass），无业务逻辑
- `tools/`：按类别拆分文件，每类一个文件（tree_read / tree_write / git_ops / task_ops）
- `core/`：通用 Agent loop，单文件，不含业务逻辑
- `agents/`：planner / localizer / editor = core.Agent + prompt + tool 集合
- 节点渐进加载：get_outline → get_node_meta → get_node_content

## 待确认问题

### Q1: description 字段的含义和来源

每个节点有 `description` 和 `content` 两个字段，`content` 是节点绑定的完整文本。
但 `description` 是什么，还没想清楚。

### Q2: 构建阶段是否需要独立的操作集

当前原子操作（delete/insert/move/split/merge）都是面向修改的。
但树的构建（初始解析 + 懒加载时的向下展开）是否需要独立的构建操作？
