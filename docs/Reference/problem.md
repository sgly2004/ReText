# Known Problems

## 1. 长文分割 → 多 Agent 并行解析再拼接（实现中）

> 把全文让一个 Agent 解析是错误的，因为一篇几十万字的长文是一定需要分割的，至于分割方式，如果是 markdown 格式，就按照#分割，没有就按照段落分割（不是一段给一个 llm，还是有长度要求的），但是这个放到 TODO 中，暂时还不需要做。

> 现在好像会把文章截取，因为生成的文档树只能覆盖部分文章。首先，这个 llm 可以处理 100ktoken 的上下文，当然你不能拉这么大，但是 50k 还是可以的。我们还是需要多 Agent 去解析，然后由一个 Agent 做二次拼接试一下，比如 Parse Agent 把文章切分一下，调用多个 parse_from_text，然后由他做一下汇总拼接。

**根因**:
- 单次 LLM 调用的输出受 `max_tokens` 限制，长文的完整 JSON tree 可能被截断。
- 即使上下文窗口支持大输入，一次性输出超大 JSON 也容易被截断或产生错误结构。

**方案**:
```
split_article() → parse_chunk() × N → merge_chunks() → reconcile_boundaries()
```

1. `split_article()` — 按 `#` 标题或 `\n\n` 段落切分，每块 ≤ 20k 字符
2. `parse_chunk(chunk_id)` × N — 每块独立调用 LLM 解析，char_span 自动加上块 offset
3. `merge_chunks()` — 纯 Python 拼接：为每块节点 ID 加前缀，创建 `n_article_root`，各块根节点成为其子节点
4. `reconcile_boundaries()` — **LLM 边界修复**（见下）

**reconcile_boundaries 设计**:

> 按段落切分不可避免地会把两段语义相关的部分给切开，分到两个 section，那么怎么办？你又不能让它重新输出一个 tree，不然会损失信息。

- 对每对相邻 chunk，取左块最后 2 个顶层子节点 + 右块前 2 个顶层子节点
- 发给 LLM（只看 description + span，不看 content），输出需要合并的节点对
- 对每个合并对 `(A, B)`：创建新的桥接父节点 `bridge_*`，`char_span = (A.start, B.end)`，A/B 子树原封不动成为其子节点
- **信息零损失**：只插入一层新结构节点，不重新解析任何内容

**影响范围**: `tools/tree_expand.py`，`prompts/parse.py`，`web/server.py`，`core/session.py`。

---

## 2. 树结构节点超出文章内容（提示词问题，已修复）

> 我发现会有树结构超出文章内容的情况，也就是树结构中某些部分不对应文章内容，但是其实前面的其他结构已经覆盖了这些内容。我觉得是提示词的问题。

**根因**: `_PARSE_SYSTEM` 只说 "Spans of siblings must be contiguous and non-overlapping"，但没有要求：
- 子节点的 span 合集必须精确覆盖父节点的 span（不多不少）
- 根节点的 span 必须覆盖全文 `[0, len(text)]`

**修复**: 在提示词中显式约束 span 覆盖规则（见 Fix 记录）。

---

## 3. 层级固定从 section 起，缺少 atomic 节点（提示词问题，已修复）

> 都是从 section 起的，但是如果我们没有 section 的层级呢，全文就是一个段落呢？现在的 subsection 看起来就是 atomic 的信息，但是并没有 atomic 的 node。

**根因**: `_PARSE_SYSTEM` 的示例层级写的是 `article/section/subsection/paragraph/union`，LLM 会模仿这个层级套用，即使文章根本没有 section 结构。同时没有约束叶节点的标签含义，导致最细粒度的节点标签模糊。

**修复**:
1. 要求 LLM 根据实际文章结构自适应选择层级，如无 section 则根节点直接到 paragraph。
2. 明确叶节点标签规则：paragraph（段落）/ union（段内语义块）/ sentence（句子级别，expand 时使用）。
