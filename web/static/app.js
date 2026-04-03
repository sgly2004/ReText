// Dendrite-v2 Web UI — app.js
'use strict';

// ── State ─────────────────────────────────────────────────────────────────────

const state = {
  articleText: '',
  tree: [],            // current flat outline
  history: [],         // [{op, round, tree_outline, article_text, node_spans}]
  historyIndex: -1,    // -1 = latest; >= 0 = viewing frame
  selectedNodeId: null,
  tasks: [],
  phase: 'IDLE',
  sessionId: null,
  running: false,
  logs: [],
  viewMode: 'text',    // 'text' | 'diff'
  nodeSpans: {},       // latest node spans {node_id: [start, end]}
};

// ── Level colours ─────────────────────────────────────────────────────────────

const LEVEL_COLORS = {
  article:    { border: '#64748b', bg: '#f1f5f9', text: '#475569' },
  section:    { border: '#6366f1', bg: '#eef2ff', text: '#4338ca' },
  subsection: { border: '#8b5cf6', bg: '#f5f3ff', text: '#6d28d9' },
  paragraph:  { border: '#0ea5e9', bg: '#e0f2fe', text: '#0369a1' },
  sentence:   { border: '#14b8a6', bg: '#f0fdfa', text: '#0f766e' },
  union:      { border: '#10b981', bg: '#ecfdf5', text: '#047857' },
};
function levelColor(level) {
  return LEVEL_COLORS[(level || '').toLowerCase()] || { border: '#9ca3af', bg: '#f9fafb', text: '#6b7280' };
}

// ── Phase / status colours ────────────────────────────────────────────────────

const PHASE_STYLES = {
  IDLE:     { dot: 'bg-gray-400',    badge: 'bg-gray-100 text-gray-600' },
  PARSE:    { dot: 'bg-indigo-500',  badge: 'bg-indigo-50 text-indigo-700' },
  PLAN:     { dot: 'bg-blue-500',    badge: 'bg-blue-50 text-blue-700' },
  LOCALIZE: { dot: 'bg-amber-500',   badge: 'bg-amber-50 text-amber-700' },
  EXECUTE:  { dot: 'bg-emerald-500', badge: 'bg-emerald-50 text-emerald-700' },
};

const STATUS_COLORS = {
  pending:     'bg-gray-100 text-gray-600',
  localized:   'bg-amber-100 text-amber-700',
  in_progress: 'bg-blue-100 text-blue-700',
  done:        'bg-emerald-100 text-emerald-700',
  failed:      'bg-red-100 text-red-700',
};
const STATUS_LABELS = {
  pending: '待处理', localized: '已定位',
  in_progress: '进行中', done: '完成', failed: '失败',
};

// ── DOM references ────────────────────────────────────────────────────────────

const $ = id => document.getElementById(id);

const els = {
  articleInput:    $('article-input'),
  revisionInput:   $('revision-input'),
  startBtn:        $('start-btn'),
  autoAccept:      $('auto-accept'),
  phaseBadge:      $('phase-badge'),
  phaseText:       $('phase-text'),
  phaseDot:        $('phase-dot'),
  phaseLabel:      $('phase-label'),
  statusIndicator: $('status-indicator'),
  tasksList:       $('tasks-list'),
  tasksCount:      $('tasks-count'),
  gatePanel:       $('gate-panel'),
  gateSummary:     $('gate-summary'),
  gateAccept:      $('gate-accept'),
  gateReject:      $('gate-reject'),
  textView:        $('text-view'),
  charCount:       $('char-count'),
  treeContainer:   $('tree-container'),
  nodeCount:       $('node-count'),
  historyTimeline: $('history-timeline'),
  historyCount:    $('history-count'),
  historyLatest:   $('history-latest'),
  runLog:          $('run-log'),
  logClear:        $('log-clear'),
  viewTextBtn:     $('view-text-btn'),
  viewDiffBtn:     $('view-diff-btn'),
  replayPrev:      $('replay-prev'),
  replayPlay:      $('replay-play'),
  replayNext:      $('replay-next'),
  replaySpeedEl:   $('replay-speed'),
  sessionsList:    $('sessions-list'),
  sessionsRefresh: $('sessions-refresh'),
};

// ── Helpers ───────────────────────────────────────────────────────────────────

function setStatus(msg) { els.statusIndicator.textContent = msg; }

function updatePhaseBadge(phase) {
  state.phase = phase;
  const s = PHASE_STYLES[phase] || PHASE_STYLES.IDLE;
  els.phaseBadge.classList.remove('hidden');
  els.phaseText.className = `inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs font-medium ${s.badge}`;
  els.phaseDot.className = `w-1.5 h-1.5 rounded-full ${s.dot}`;
  els.phaseLabel.textContent = phase;
}

function outlineToHierarchy(outline) {
  if (!outline || !outline.length) return null;
  const nodes = outline.map(n => ({ ...n, children: [] }));
  const roots = [];
  const stack = [];
  for (const node of nodes) {
    while (stack.length && stack[stack.length - 1].depth >= node.depth) stack.pop();
    if (!stack.length) roots.push(node);
    else stack[stack.length - 1].children.push(node);
    stack.push(node);
  }
  return roots.length === 1 ? roots[0]
    : { node_id: '__root__', level: 'root', description: 'root', depth: -1, children: roots };
}

function formatOpName(op) {
  return { parse_from_text:'解析文章', expand:'展开节点', delete:'删除节点',
           insert:'插入节点', move:'移动节点', split:'分割节点', merge:'合并节点' }[op] || op;
}

// ── Run Log ───────────────────────────────────────────────────────────────────

const LOG_STYLES = {
  llm:   { color: '#6366f1', prefix: '◎ LLM' },
  tool:  { color: '#10b981', prefix: '⚙ TOOL' },
  phase: { color: '#f59e0b', prefix: '▶ PHASE' },
  gate:  { color: '#8b5cf6', prefix: '⏸ GATE' },
  info:  { color: '#6b7280', prefix: '· INFO' },
  error: { color: '#ef4444', prefix: '✗ ERR' },
};

function appendLog(entry) {
  state.logs.push(entry);
  const style = LOG_STYLES[entry.level] || LOG_STYLES.info;
  const placeholder = els.runLog.querySelector('.text-gray-400');
  if (placeholder) placeholder.remove();
  const line = document.createElement('div');
  line.className = 'log-line flex gap-1.5 py-0.5 border-b border-gray-50 last:border-0';
  const ts = document.createElement('span');
  ts.className = 'shrink-0 text-gray-300 select-none'; ts.textContent = entry.ts || '';
  const prefix = document.createElement('span');
  prefix.className = 'shrink-0 font-medium select-none'; prefix.style.color = style.color;
  prefix.textContent = style.prefix;
  const msg = document.createElement('span');
  msg.className = 'text-gray-700 break-all whitespace-pre-wrap'; msg.textContent = entry.message;
  line.append(ts, prefix, msg);
  els.runLog.appendChild(line);
  els.runLog.scrollTop = els.runLog.scrollHeight;
  while (els.runLog.children.length > 500) els.runLog.removeChild(els.runLog.firstChild);
}

function clearLog() {
  state.logs = [];
  els.runLog.innerHTML = '<div class="text-gray-400">已清空</div>';
}

// ── View mode ─────────────────────────────────────────────────────────────────

function setViewMode(mode) {
  state.viewMode = mode;
  const active   = 'bg-indigo-600 text-white font-medium';
  const inactive = 'bg-white text-gray-500 hover:bg-gray-50 font-medium';
  els.viewTextBtn.className = `px-2 py-0.5 transition ${mode === 'text' ? active : inactive}`;
  els.viewDiffBtn.className = `px-2 py-0.5 transition ${mode === 'diff' ? active : inactive}`;
  refreshViews();
}

// ── Word-level diff ───────────────────────────────────────────────────────────

function tokenize(text) {
  // Split into words, whitespace, and punctuation tokens
  return text.match(/[^\s\n]+|\n+|\s+/g) || [];
}

function computeWordDiff(oldText, newText) {
  const oldTok = tokenize(oldText || '');
  const newTok = tokenize(newText || '');
  const m = oldTok.length, n = newTok.length;

  // For very large texts, do a coarser sentence-level diff
  if (m > 1500 || n > 1500) {
    return computeSentenceDiff(oldText || '', newText || '');
  }

  // LCS DP
  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
  for (let i = 1; i <= m; i++)
    for (let j = 1; j <= n; j++)
      dp[i][j] = oldTok[i-1] === newTok[j-1] ? dp[i-1][j-1] + 1 : Math.max(dp[i-1][j], dp[i][j-1]);

  // Backtrack
  const chunks = [];
  let i = m, j = n;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && oldTok[i-1] === newTok[j-1]) {
      chunks.unshift({ type: 'equal', text: oldTok[i-1] }); i--; j--;
    } else if (j > 0 && (i === 0 || dp[i][j-1] >= dp[i-1][j])) {
      chunks.unshift({ type: 'insert', text: newTok[j-1] }); j--;
    } else {
      chunks.unshift({ type: 'delete', text: oldTok[i-1] }); i--;
    }
  }
  return chunks;
}

function computeSentenceDiff(oldText, newText) {
  // Coarse diff: split by sentence-ending punctuation
  const split = t => (t.match(/[^。！？.!?\n]+[。！？.!?\n]*/g) || [t]);
  const oldS = split(oldText), newS = split(newText);
  const m = oldS.length, n = newS.length;
  const dp = Array.from({ length: m + 1 }, () => new Array(n + 1).fill(0));
  for (let i = 1; i <= m; i++)
    for (let j = 1; j <= n; j++)
      dp[i][j] = oldS[i-1] === newS[j-1] ? dp[i-1][j-1]+1 : Math.max(dp[i-1][j], dp[i][j-1]);
  const chunks = [];
  let i = m, j = n;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && oldS[i-1] === newS[j-1]) {
      chunks.unshift({ type: 'equal', text: oldS[i-1] }); i--; j--;
    } else if (j > 0 && (i === 0 || dp[i][j-1] >= dp[i-1][j])) {
      chunks.unshift({ type: 'insert', text: newS[j-1] }); j--;
    } else {
      chunks.unshift({ type: 'delete', text: oldS[i-1] }); i--;
    }
  }
  return chunks;
}

// ── Text View ─────────────────────────────────────────────────────────────────

// Build a set of all leaf descendant node IDs for a given node ID.
// outline is the flat array; parentMap maps nodeId → parentId (we need childrenMap).
function getLeafDescendants(nodeId, outline) {
  // Build children map from flat outline
  const children = {};
  for (const n of outline) {
    if (!children[n.node_id]) children[n.node_id] = [];
  }
  // Use depth to reconstruct parent-child
  const stack = [];
  for (const n of outline) {
    while (stack.length && stack[stack.length-1].depth >= n.depth) stack.pop();
    if (stack.length) {
      const parentId = stack[stack.length-1].node_id;
      if (!children[parentId]) children[parentId] = [];
      children[parentId].push(n.node_id);
    }
    stack.push(n);
  }

  // DFS to collect leaf descendants of nodeId
  const leaves = [];
  function dfs(id) {
    const kids = children[id] || [];
    if (kids.length === 0) { leaves.push(id); return; }
    for (const kid of kids) dfs(kid);
  }
  dfs(nodeId);
  return leaves;
}

function renderTextView(articleText, outline, selectedNodeId, nodeSpans) {
  els.charCount.textContent = `${(articleText || '').length} 字符`;
  if (!articleText) {
    els.textView.innerHTML = '<span class="text-gray-400 text-xs">输入文章内容后点击"开始修改"</span>';
    return;
  }
  els.textView.innerHTML = '';
  const container = document.createElement('div');
  container.className = 'relative';

  if (!nodeSpans || !Object.keys(nodeSpans).length) {
    const sp = document.createElement('span');
    sp.textContent = articleText;
    container.appendChild(sp);
    els.textView.appendChild(container);
    return;
  }

  // Determine which nodes to highlight:
  // - Only LEAF nodes get individual spans (children_count === 0)
  // - When a branch node is selected, highlight ALL its leaf descendants
  const leafIds = new Set(
    (outline || []).filter(n => n.children_count === 0).map(n => n.node_id)
  );

  // If selectedNodeId is a branch node, collect its leaf descendants for secondary highlight
  const selectedNode = (outline || []).find(n => n.node_id === selectedNodeId);
  const isBranchSelected = selectedNode && selectedNode.children_count > 0;
  const branchLeaves = isBranchSelected
    ? new Set(getLeafDescendants(selectedNodeId, outline || []))
    : null;

  // Build spans from leaf nodes only; sort by start ascending, end ascending
  // (so shorter/leaf spans come first for any ties)
  const allSpans = Object.entries(nodeSpans)
    .filter(([id]) => leafIds.has(id))
    .map(([id, cs]) => ({ id, start: cs[0], end: cs[1] }))
    .filter(s => s.end > s.start)
    .sort((a, b) => a.start - b.start || a.end - b.end);

  // Drop any remaining overlaps (shouldn't happen for true leaf nodes but guard anyway)
  const kept = [];
  for (const seg of allSpans) {
    if (kept.length && seg.start < kept[kept.length - 1].end) continue;
    kept.push(seg);
  }

  let pos = 0;
  for (const seg of kept) {
    if (seg.start > pos) {
      const gap = document.createElement('span');
      gap.className = 'text-gray-500';
      gap.textContent = articleText.slice(pos, seg.start);
      container.appendChild(gap);
    }
    const sp = document.createElement('span');
    sp.dataset.nodeId = seg.id;

    const isDirectSel = seg.id === selectedNodeId;
    const isBranchChild = branchLeaves && branchLeaves.has(seg.id);
    sp.className = [
      'node-span cursor-pointer transition-colors duration-150 rounded-sm',
      isDirectSel  ? 'bg-yellow-100 ring-1 ring-yellow-400 text-gray-900' :
      isBranchChild? 'bg-amber-50 ring-1 ring-amber-200 text-gray-800' :
                     'hover:bg-blue-50',
    ].join(' ');
    sp.textContent = articleText.slice(seg.start, seg.end);
    sp.addEventListener('click', () => selectNode(seg.id));
    container.appendChild(sp);
    pos = seg.end;
  }
  if (pos < articleText.length) {
    const tail = document.createElement('span');
    tail.textContent = articleText.slice(pos);
    container.appendChild(tail);
  }
  els.textView.appendChild(container);

  // Scroll to the selected span (or the first branch-child span)
  if (selectedNodeId) {
    const directEl = els.textView.querySelector(`[data-node-id="${selectedNodeId}"]`);
    const target = directEl || (isBranchSelected ? els.textView.querySelector('.bg-amber-50') : null);
    if (target) target.scrollIntoView({ block: 'center', behavior: 'smooth' });
  }
}

// ── Diff View ─────────────────────────────────────────────────────────────────

function renderDiffView(prevText, currText) {
  const diff = computeWordDiff(prevText || '', currText || '');
  els.charCount.textContent = `${(currText || '').length} 字符`;
  els.textView.innerHTML = '';

  // Stats
  const added   = diff.filter(d => d.type === 'insert').reduce((s, d) => s + d.text.length, 0);
  const removed = diff.filter(d => d.type === 'delete').reduce((s, d) => s + d.text.length, 0);
  const hasChanges = added > 0 || removed > 0;

  if (hasChanges) {
    const stats = document.createElement('div');
    stats.className = 'flex gap-3 text-xs mb-3 pb-2 border-b border-gray-100';
    stats.innerHTML = `
      <span class="text-green-700">+${added} 字新增</span>
      <span class="text-red-600">−${removed} 字删除</span>
      <span class="text-gray-400">净变化 ${added - removed > 0 ? '+' : ''}${added - removed}</span>
    `;
    els.textView.appendChild(stats);
  }

  const container = document.createElement('div');
  container.className = 'article-text leading-7';

  if (!hasChanges) {
    container.innerHTML = '<span class="text-gray-400 text-xs">此步无文本变化</span>';
    els.textView.appendChild(container);
    return;
  }

  for (const chunk of diff) {
    if (chunk.type === 'equal') {
      container.appendChild(document.createTextNode(chunk.text));
    } else if (chunk.type === 'delete') {
      const sp = document.createElement('span');
      sp.className = 'diff-del';
      sp.textContent = chunk.text;
      container.appendChild(sp);
    } else {
      const sp = document.createElement('span');
      sp.className = 'diff-ins';
      sp.textContent = chunk.text;
      container.appendChild(sp);
    }
  }
  els.textView.appendChild(container);
}

// ── Tree View ─────────────────────────────────────────────────────────────────

function renderTreeView(outline, selectedNodeId, diffMap) {
  els.nodeCount.textContent = `${(outline || []).length} nodes`;
  const container = els.treeContainer;

  if (!outline || !outline.length) {
    container.innerHTML = '<div class="text-xs text-gray-400 py-8 text-center">解析后显示树结构</div>';
    return;
  }

  const hier = outlineToHierarchy(outline);
  if (!hier) return;

  container.innerHTML = '';
  const root = d3.hierarchy(hier);

  // Count diff stats for header
  let added = 0, removed = 0;
  if (diffMap) {
    Object.values(diffMap).forEach(v => { if (v === 'added') added++; else removed++; });
  }

  function renderNode(node, parent) {
    const d = node.data;
    if (d.node_id === '__root__') {
      for (const c of (node.children || [])) renderNode(c, parent);
      return;
    }
    const col = levelColor(d.level);
    const diff = diffMap ? diffMap[d.node_id] : null;

    const item = document.createElement('div');
    item.className = [
      'tree-node flex items-start gap-2 px-2 py-1.5 rounded cursor-pointer select-none transition-colors',
      selectedNodeId === d.node_id ? 'bg-yellow-50 ring-1 ring-yellow-300' : 'hover:bg-gray-100',
      diff === 'added'   ? 'ring-1 ring-green-300 bg-green-50' : '',
      diff === 'removed' ? 'ring-1 ring-red-200 bg-red-50 opacity-60' : '',
    ].join(' ');
    item.style.marginLeft = `${d.depth * 16}px`;
    item.dataset.nodeId = d.node_id;

    const bar = document.createElement('div');
    bar.className = 'flex-none w-0.5 self-stretch rounded-full mt-0.5';
    bar.style.backgroundColor = col.border;
    item.appendChild(bar);

    const content = document.createElement('div');
    content.className = 'flex-1 min-w-0';

    const topRow = document.createElement('div');
    topRow.className = 'flex items-center gap-1.5 mb-0.5 flex-wrap';

    const badge = document.createElement('span');
    badge.className = 'text-xs px-1 py-0 rounded font-medium shrink-0';
    badge.style.cssText = `background:${col.bg};color:${col.text}`;
    badge.textContent = d.level;
    topRow.appendChild(badge);

    const nodeIdEl = document.createElement('span');
    nodeIdEl.className = 'text-xs text-gray-400 font-mono shrink-0';
    nodeIdEl.textContent = d.node_id;
    topRow.appendChild(nodeIdEl);

    if (d.is_expanded) {
      const ic = document.createElement('span');
      ic.className = 'text-xs text-indigo-400 shrink-0'; ic.title = '已展开'; ic.textContent = '◆';
      topRow.appendChild(ic);
    } else if (d.children_count > 0) {
      const ic = document.createElement('span');
      ic.className = 'text-xs text-gray-300 shrink-0'; ic.title = '可展开'; ic.textContent = '◇';
      topRow.appendChild(ic);
    }

    if (diff) {
      const db = document.createElement('span');
      db.className = `text-xs px-1 rounded font-medium ${diff === 'added' ? 'bg-green-100 text-green-700' : 'bg-red-100 text-red-600'}`;
      db.textContent = diff === 'added' ? '＋新增' : '－删除';
      topRow.appendChild(db);
    }
    content.appendChild(topRow);

    const desc = document.createElement('div');
    desc.className = 'text-xs text-gray-600 leading-relaxed';
    const raw = d.description || '';
    desc.textContent = raw.length > 90 ? raw.slice(0, 90) + '…' : raw;
    if (diff === 'removed') desc.style.textDecoration = 'line-through';
    content.appendChild(desc);

    item.appendChild(content);
    item.addEventListener('click', () => selectNode(d.node_id));
    parent.appendChild(item);
    for (const c of (node.children || [])) renderNode(c, parent);
  }

  renderNode(root, container);
}

// ── Selection ─────────────────────────────────────────────────────────────────

function selectNode(nodeId) {
  state.selectedNodeId = nodeId === state.selectedNodeId ? null : nodeId;
  // Force text mode when clicking a node so highlighting is visible
  if (state.selectedNodeId && state.viewMode === 'diff') setViewMode('text');
  else refreshViews();
}

// ── Replay controls ───────────────────────────────────────────────────────────

let _replayTimer = null;

function updateReplayButtons() {
  const total = state.history.length;
  const idx = state.historyIndex === -1 ? total - 1 : state.historyIndex;
  els.replayPrev.disabled = total === 0 || idx <= 0;
  els.replayNext.disabled = total === 0 || idx >= total - 1;
  els.replayPlay.textContent = _replayTimer ? '⏸' : '▶';
  els.replayPlay.title = _replayTimer ? '暂停' : '播放';
}

function replayGoTo(idx) {
  const maxIdx = state.history.length - 1;
  if (maxIdx < 0) return;
  idx = Math.max(0, Math.min(maxIdx, idx));
  state.historyIndex = idx;
  els.historyLatest.classList.toggle('hidden', idx === maxIdx);
  refreshViews();
  renderHistory();
  updateReplayButtons();
}

function replayStep(delta) {
  const cur = state.historyIndex === -1 ? state.history.length - 1 : state.historyIndex;
  replayGoTo(cur + delta);
}

function replayPlay() {
  if (_replayTimer) { replayPause(); return; }
  if (!state.history.length) return;
  const cur = state.historyIndex === -1 ? state.history.length - 1 : state.historyIndex;
  // Restart from beginning if already at end
  if (cur >= state.history.length - 1) replayGoTo(0);
  const speed = parseInt(els.replaySpeedEl.value) || 1200;
  function tick() {
    const ci = state.historyIndex === -1 ? state.history.length - 1 : state.historyIndex;
    if (ci < state.history.length - 1) {
      replayGoTo(ci + 1);
      _replayTimer = setTimeout(tick, speed);
    } else {
      replayPause();
      state.historyIndex = -1;
      els.historyLatest.classList.add('hidden');
      refreshViews();
      renderHistory();
    }
  }
  _replayTimer = setTimeout(tick, speed);
  updateReplayButtons();
}

function replayPause() {
  clearTimeout(_replayTimer);
  _replayTimer = null;
  updateReplayButtons();
}

// ── History Timeline ──────────────────────────────────────────────────────────

function renderHistory() {
  const timeline = els.historyTimeline;
  els.historyCount.textContent = `${state.history.length} 步`;
  updateReplayButtons();

  if (!state.history.length) {
    timeline.innerHTML = '<div class="text-xs text-gray-400 py-1">等待操作…</div>';
    return;
  }
  timeline.innerHTML = '';

  state.history.forEach((frame, i) => {
    const isActive = state.historyIndex === i || (state.historyIndex === -1 && i === state.history.length - 1);
    const card = document.createElement('button');
    card.className = `history-card flex-none flex flex-col items-start gap-0.5 px-2.5 py-1.5 rounded border text-left transition ${
      isActive ? 'border-indigo-300 bg-indigo-50 text-indigo-700' : 'border-gray-200 bg-white text-gray-600 hover:border-gray-300 hover:bg-gray-50'
    }`;

    const opEl = document.createElement('span');
    opEl.className = 'text-xs font-medium';
    opEl.textContent = `#${frame.round} ${formatOpName(frame.op)}`;
    card.appendChild(opEl);

    const meta = document.createElement('span');
    meta.className = 'text-xs opacity-60';
    meta.textContent = `${frame.tree_outline.length} nodes · ${(frame.article_text || '').length} 字`;
    card.appendChild(meta);

    card.addEventListener('click', () => {
      replayGoTo(i);
      els.historyLatest.classList.toggle('hidden', i === state.history.length - 1);
    });
    timeline.appendChild(card);
  });

  timeline.scrollLeft = timeline.scrollWidth;
}

// ── Diff between outlines ─────────────────────────────────────────────────────

function computeTreeDiff(prevOutline, currOutline) {
  const prevIds = new Set((prevOutline || []).map(n => n.node_id));
  const currIds = new Set((currOutline || []).map(n => n.node_id));
  const map = {};
  for (const n of (currOutline || [])) if (!prevIds.has(n.node_id)) map[n.node_id] = 'added';
  for (const n of (prevOutline || [])) if (!currIds.has(n.node_id)) map[n.node_id] = 'removed';
  return map;
}

// ── Task list ─────────────────────────────────────────────────────────────────

function renderTasks(tasks) {
  state.tasks = tasks;
  els.tasksCount.textContent = `${tasks.length} tasks`;
  if (!tasks.length) {
    els.tasksList.innerHTML = '<div class="text-xs text-gray-400 py-2 text-center">暂无任务</div>';
    return;
  }
  els.tasksList.innerHTML = '';
  for (const t of tasks) {
    const item = document.createElement('div');
    item.className = 'rounded-md border border-gray-100 bg-gray-50 px-2.5 py-2';
    const topRow = document.createElement('div');
    topRow.className = 'flex items-center gap-1.5 mb-1';
    const badge = document.createElement('span');
    badge.className = `text-xs px-1.5 py-0.5 rounded font-medium ${STATUS_COLORS[t.status] || 'bg-gray-100 text-gray-600'}`;
    badge.textContent = STATUS_LABELS[t.status] || t.status;
    topRow.appendChild(badge);
    const tid = document.createElement('span');
    tid.className = 'text-xs text-gray-400 font-mono truncate';
    tid.textContent = t.task_id;
    topRow.appendChild(tid);
    item.appendChild(topRow);
    const desc = document.createElement('div');
    desc.className = 'text-xs text-gray-700 leading-relaxed';
    desc.textContent = t.description;
    item.appendChild(desc);
    if (t.ops_hint) {
      const hint = document.createElement('div');
      hint.className = 'text-xs text-gray-400 mt-0.5';
      hint.textContent = `ops: ${t.ops_hint}`;
      item.appendChild(hint);
    }
    if (t.target_nodes && t.target_nodes.length) {
      const chips = document.createElement('div');
      chips.className = 'flex flex-wrap gap-1 mt-1';
      for (const nid of t.target_nodes) {
        const chip = document.createElement('span');
        chip.className = 'text-xs bg-sky-50 text-sky-700 border border-sky-200 rounded px-1 font-mono cursor-pointer hover:bg-sky-100';
        chip.textContent = nid;
        chip.addEventListener('click', () => selectNode(nid));
        chips.appendChild(chip);
      }
      item.appendChild(chips);
    }
    els.tasksList.appendChild(item);
  }
}

// ── Refresh all views ─────────────────────────────────────────────────────────

function refreshViews() {
  const idx = state.historyIndex;
  const isHist = idx >= 0 && idx < state.history.length;

  let outline, articleText, nodeSpans, prevArticleText = null;
  let treeDiff = null;

  if (isHist) {
    const frame = state.history[idx];
    outline      = frame.tree_outline;
    articleText  = frame.article_text;
    nodeSpans    = frame.node_spans || {};
    if (idx > 0) {
      const prev = state.history[idx - 1];
      prevArticleText = prev.article_text;
      treeDiff = computeTreeDiff(prev.tree_outline, outline);
    }
  } else {
    outline     = state.tree;
    articleText = state.articleText;
    nodeSpans   = state.nodeSpans;
    if (state.history.length >= 2) {
      const prev = state.history[state.history.length - 2];
      prevArticleText = prev.article_text;
      treeDiff = computeTreeDiff(prev.tree_outline, outline);
    }
  }

  if (state.viewMode === 'diff') {
    renderDiffView(prevArticleText || '', articleText || state.articleText || '');
  } else {
    renderTextView(articleText || state.articleText || '', outline, state.selectedNodeId, nodeSpans);
  }
  renderTreeView(outline, state.selectedNodeId, treeDiff);
}

// ── Past Sessions ─────────────────────────────────────────────────────────────

async function loadSessionList() {
  try {
    const resp = await fetch('/sessions');
    const sessions = await resp.json();
    renderSessionList(sessions);
  } catch {
    els.sessionsList.innerHTML = '<div class="text-xs text-red-400 text-center py-2">加载失败</div>';
  }
}

function renderSessionList(sessions) {
  if (!sessions || sessions.length === 0) {
    els.sessionsList.innerHTML = '<div class="text-xs text-gray-400 text-center py-2">暂无记录</div>';
    return;
  }
  els.sessionsList.innerHTML = '';
  for (const s of sessions) {
    const item = document.createElement('div');
    item.className = 'flex items-center gap-1.5 px-1.5 py-1 rounded hover:bg-gray-50 group';

    const meta = document.createElement('div');
    meta.className = 'flex-1 min-w-0';

    const topLine = document.createElement('div');
    topLine.className = 'flex items-center gap-1 text-xs';

    const statusDot = document.createElement('span');
    statusDot.className = `w-1.5 h-1.5 rounded-full shrink-0 ${s.status === 'done' ? 'bg-emerald-400' : 'bg-red-400'}`;
    topLine.appendChild(statusDot);

    const time = document.createElement('span');
    time.className = 'text-gray-400 shrink-0';
    time.textContent = (s.started_at || '').slice(11, 16);  // HH:MM
    topLine.appendChild(time);

    const req = document.createElement('span');
    req.className = 'text-gray-700 truncate';
    req.textContent = s.revision_request || '(无需求)';
    topLine.appendChild(req);

    meta.appendChild(topLine);

    const botLine = document.createElement('div');
    botLine.className = 'text-xs text-gray-400 truncate pl-3';
    botLine.textContent = `${s.op_count} 步 · ${(s.article_preview || '').slice(0, 30)}…`;
    meta.appendChild(botLine);

    item.appendChild(meta);

    const loadBtn = document.createElement('button');
    loadBtn.className = 'shrink-0 text-xs text-indigo-500 hover:text-indigo-700 opacity-0 group-hover:opacity-100 transition px-1';
    loadBtn.textContent = '载入';
    loadBtn.addEventListener('click', () => loadPastSession(s.session_id));
    item.appendChild(loadBtn);

    els.sessionsList.appendChild(item);
  }
}

async function loadPastSession(sessionId) {
  try {
    setStatus(`载入会话 ${sessionId.slice(0, 8)}…`);
    const resp = await fetch(`/session/${sessionId}/snapshots`);
    if (!resp.ok) { setStatus('载入失败'); return; }
    const snapshots = await resp.json();

    replayPause();
    state.tree = [];
    state.history = [];
    state.historyIndex = -1;
    state.selectedNodeId = null;
    state.nodeSpans = {};
    state.articleText = '';
    state.viewMode = 'text';
    setViewMode('text');

    for (const snap of snapshots) {
      if (snap.node_spans) state.nodeSpans = snap.node_spans;
      state.tree = snap.tree_outline;
      state.articleText = snap.article_text;
      state.history.push({
        op: snap.op,
        round: snap.round,
        tree_outline: [...snap.tree_outline],
        article_text: snap.article_text,
        node_spans: snap.node_spans || {},
      });
    }

    state.historyIndex = -1;
    refreshViews();
    renderHistory();
    renderTasks([]);
    els.historyLatest.classList.add('hidden');
    setStatus(`已载入 ${snapshots.length} 步历史`);
  } catch (e) {
    setStatus(`载入失败: ${e.message}`);
  }
}

// ── SSE Event Handlers ────────────────────────────────────────────────────────

function handleEvent(event) {
  const data = JSON.parse(event.data);

  switch (data.type) {
    case 'log':
      appendLog(data);
      break;

    case 'phase_change':
      updatePhaseBadge(data.state);
      setStatus(`阶段: ${data.state}`);
      break;

    case 'tree_snapshot':
      state.tree = data.tree_outline;
      state.articleText = data.article_text;
      if (data.node_spans) state.nodeSpans = data.node_spans;

      state.history.push({
        op: data.op,
        round: data.round,
        tree_outline: [...data.tree_outline],
        article_text: data.article_text,
        node_spans: data.node_spans || {},   // stored per-frame for historical view
      });

      if (state.historyIndex === -1) refreshViews();
      renderHistory();
      setStatus(`${formatOpName(data.op)} (round ${data.round})`);
      break;

    case 'task_update':
      renderTasks(data.tasks);
      break;

    case 'gate_request':
      if (!els.autoAccept.checked) {
        els.gatePanel.classList.remove('hidden');
        els.gateSummary.textContent = data.summary;
        els.gatePanel.dataset.phase = data.phase;
      }
      setStatus(`等待确认: ${data.phase}`);
      break;

    case 'done':
      state.articleText = data.article_text;
      state.running = false;
      els.startBtn.disabled = false;
      els.startBtn.innerHTML = `<svg class="w-3.5 h-3.5" viewBox="0 0 16 16" fill="currentColor"><path d="M3 2.5l10 5.5-10 5.5V2.5z"/></svg> 重新开始`;
      updatePhaseBadge('IDLE');
      setStatus('完成');
      refreshViews();
      setTimeout(loadSessionList, 500);  // refresh past sessions list
      break;

    case 'error':
      setStatus(`错误: ${data.message}`);
      state.running = false;
      els.startBtn.disabled = false;
      break;
  }
}

// ── Session Start ─────────────────────────────────────────────────────────────

async function startSession() {
  const articleText     = els.articleInput.value.trim();
  const revisionRequest = els.revisionInput.value.trim();
  if (!articleText)     { alert('请输入文章内容'); return; }
  if (!revisionRequest) { alert('请输入修改需求'); return; }

  replayPause();
  state.tree = []; state.history = []; state.historyIndex = -1;
  state.selectedNodeId = null; state.tasks = [];
  state.nodeSpans = {}; state.articleText = articleText;
  state.running = true; state.viewMode = 'text';
  clearLog(); setViewMode('text');
  refreshViews(); renderTasks([]); renderHistory();
  els.gatePanel.classList.add('hidden');
  els.historyLatest.classList.add('hidden');

  els.startBtn.disabled = true;
  els.startBtn.innerHTML = `<svg class="w-3.5 h-3.5 animate-spin" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/></svg> 运行中…`;
  setStatus('启动会话…'); updatePhaseBadge('IDLE');

  try {
    const resp = await fetch('/session/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ article_text: articleText, revision_request: revisionRequest, auto_accept: els.autoAccept.checked }),
    });
    const { session_id } = await resp.json();
    state.sessionId = session_id;

    const evtSource = new EventSource(`/session/${session_id}/events`);
    evtSource.onmessage = handleEvent;
    evtSource.onerror = () => {
      if (state.running) { setStatus('连接中断'); state.running = false; els.startBtn.disabled = false; }
      evtSource.close();
    };
  } catch (err) {
    setStatus(`启动失败: ${err.message}`);
    state.running = false; els.startBtn.disabled = false;
  }
}

// ── Event Listeners ───────────────────────────────────────────────────────────

els.viewTextBtn.addEventListener('click', () => setViewMode('text'));
els.viewDiffBtn.addEventListener('click', () => setViewMode('diff'));

els.replayPrev.addEventListener('click', () => replayStep(-1));
els.replayNext.addEventListener('click', () => replayStep(+1));
els.replayPlay.addEventListener('click', replayPlay);

els.gateAccept.addEventListener('click', async () => {
  if (!state.sessionId) return;
  await fetch(`/session/${state.sessionId}/gate`, {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ accepted: true, feedback: '' }),
  });
  els.gatePanel.classList.add('hidden');
});

els.gateReject.addEventListener('click', async () => {
  const feedback = prompt('请输入拒绝反馈（可选）:') || '';
  if (!state.sessionId) return;
  await fetch(`/session/${state.sessionId}/gate`, {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ accepted: false, feedback }),
  });
  els.gatePanel.classList.add('hidden');
});

els.historyLatest.addEventListener('click', () => {
  replayPause();
  state.historyIndex = -1;
  els.historyLatest.classList.add('hidden');
  refreshViews(); renderHistory();
});

els.logClear.addEventListener('click', clearLog);
els.startBtn.addEventListener('click', startSession);
els.sessionsRefresh.addEventListener('click', loadSessionList);

document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !state.running) startSession();
  // Arrow keys for step-through when not in an input
  if (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowLeft')  replayStep(-1);
  if (e.key === 'ArrowRight') replayStep(+1);
  if (e.key === ' ')          { e.preventDefault(); replayPlay(); }
});

// ── Initial render ────────────────────────────────────────────────────────────

state.nodeSpans = {};
setViewMode('text');
loadSessionList();
