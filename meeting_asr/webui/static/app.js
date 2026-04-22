// lsum — single-page meeting ASR + summary frontend

const $ = (id) => document.getElementById(id);
const api = (path, opts = {}) => fetch(path, {
  ...opts,
  headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
}).then(async (r) => {
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
});

const state = {
  source: "mic",
  filePath: null,
  sessionId: null,
  running: false,
  ws: null,
  wsRetry: 0,
  evtCount: 0,
  utters: new Map(),   // utt_id -> {text, speaker, ts_start, ts_end, final}
  finals: [],
  rolling: [],
  speakerColors: new Map(), // raw speaker id -> .spk-N class
  summary: null,       // final summary payload
  activeTab: "overview",
};

// ── Audio source controls ─────────────────────────────────────
function initSegmented() {
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (state.running) return;
      const src = btn.dataset.source;
      document.querySelectorAll(".seg-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
      state.source = src;
      $("filePicker").classList.toggle("hidden", src !== "file");
      await api("/api/config", {
        method: "POST",
        body: JSON.stringify({ audio: { source: src } }),
      });
      if (src === "file") refreshFiles();
      updateStartEnabled();
    });
  });
}

async function refreshFiles() {
  try {
    const { files, dir } = await api("/api/audio-files");
    const sel = $("fileSelect");
    const prev = sel.value;
    sel.innerHTML = `<option value="">— 选择文件 (${files.length}) —</option>`;
    for (const f of files) {
      const kb = (f.size / 1024).toFixed(0);
      const o = document.createElement("option");
      o.value = f.name;
      o.textContent = `${f.name}  · ${kb} KB`;
      sel.appendChild(o);
    }
    if (prev && files.some((f) => f.name === prev)) sel.value = prev;
    sel.title = `扫描目录: ${dir}`;
  } catch (e) {
    console.error("refresh files:", e);
  }
}

// ── Session controls ──────────────────────────────────────────
async function startSession() {
  if (state.source === "file" && !$("fileSelect").value) {
    flashStatus("请先选择音频文件", "error");
    return;
  }
  if (state.source === "file") {
    await api("/api/config", {
      method: "POST",
      body: JSON.stringify({ audio: { file_path: $("fileSelect").value } }),
    });
  }
  try {
    const { session_id } = await api("/sessions", { method: "POST" });
    state.sessionId = session_id;
    state.running = true;
    state.utters.clear();
    state.finals = [];
    state.rolling = [];
    state.summary = null;
    renderTranscript();
    renderSummary();
    $("sessionId").textContent = session_id;
    $("startBtn").classList.add("hidden");
    $("stopBtn").classList.remove("hidden");
    $("markBtn").disabled = false;
    document.querySelectorAll(".seg-btn, #fileSelect, #refreshFiles")
      .forEach((el) => (el.disabled = true));
    setStatus("recording", "录制中");
  } catch (e) {
    flashStatus("开始失败: " + e.message, "error");
  }
}

async function stopSession() {
  if (!state.sessionId) return;
  $("stopBtn").disabled = true;
  setStatus("connecting", "生成摘要中…");
  try {
    await api(`/sessions/${state.sessionId}/stop`, { method: "POST" });
  } catch (e) {
    console.error(e);
  }
  state.running = false;
  $("stopBtn").disabled = false;
  $("stopBtn").classList.add("hidden");
  $("startBtn").classList.remove("hidden");
  $("markBtn").disabled = true;
  document.querySelectorAll(".seg-btn, #fileSelect, #refreshFiles")
    .forEach((el) => (el.disabled = false));
  setStatus("idle", "空闲");
}

async function markMoment() {
  if (!state.sessionId) return;
  const label = prompt("标记内容（例如：重要 / 决议 / 后续跟进）", "重要");
  if (label == null) return;
  await api(`/sessions/${state.sessionId}/mark`, {
    method: "POST",
    body: JSON.stringify({ label }),
  });
}

function updateStartEnabled() {
  const canStart = state.source === "mic" || $("fileSelect").value;
  $("startBtn").disabled = !canStart;
}

// ── Status ────────────────────────────────────────────────────
function setStatus(kind, text) {
  const dot = $("statusDot");
  dot.className = "dot dot-" + kind;
  $("statusText").textContent = text;
}
let flashTimer = null;
function flashStatus(text, kind) {
  const prevText = $("statusText").textContent;
  const prevKind = $("statusDot").className.replace("dot dot-", "");
  setStatus(kind, text);
  if (flashTimer) clearTimeout(flashTimer);
  flashTimer = setTimeout(() => setStatus(prevKind, prevText), 2500);
}

// ── WebSocket ─────────────────────────────────────────────────
function connectWS() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${location.hostname}:${state.wsPort}`;
  $("wsState").textContent = "WS: 连接中…";
  const ws = new WebSocket(url);
  state.ws = ws;
  ws.onopen = () => {
    $("wsState").textContent = "WS: 已连接";
    state.wsRetry = 0;
  };
  ws.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      handleEvent(msg);
    } catch (e) {
      console.error("bad ws msg", e);
    }
  };
  ws.onclose = () => {
    $("wsState").textContent = "WS: 已断开";
    state.wsRetry++;
    const delay = Math.min(5000, 400 * Math.pow(2, state.wsRetry));
    setTimeout(connectWS, delay);
  };
  ws.onerror = () => ws.close();
}

// ── Event handling ────────────────────────────────────────────
function handleEvent(ev) {
  state.evtCount++;
  $("evtCount").textContent = `事件: ${state.evtCount}`;

  switch (ev.type) {
    case "session_start":
      $("sessionId").textContent = ev.session_id;
      state.sessionId = ev.session_id;
      break;
    case "partial":
      upsertUtt(ev.utt_id, {
        text: ev.text,
        speaker: ev.speaker,
        ts_start: ev.ts_start ?? ev.ts,
        ts_end: ev.ts,
        final: false,
      });
      break;
    case "final":
      upsertUtt(ev.utt_id, {
        text: ev.text,
        speaker: ev.speaker,
        ts_start: ev.ts_start,
        ts_end: ev.ts_end,
        final: true,
      });
      state.finals.push(ev);
      break;
    case "speaker_remap":
      // retroactively rename speaker on existing bubbles
      for (const u of state.utters.values()) {
        if (u.speaker === ev.from) u.speaker = ev.to;
      }
      for (const f of state.finals) if (f.speaker === ev.from) f.speaker = ev.to;
      break;
    case "mark":
      state.utters.set(`__mark_${state.evtCount}`, {
        type: "mark",
        label: ev.label,
        ts: ev.ts ?? 0,
      });
      break;
    case "rolling_summary":
      state.rolling.push(ev);
      break;
    case "summary":
    case "final_summary":
      state.summary = ev;
      break;
    case "session_end":
      // summary already emitted before session_end in orchestrator
      break;
    case "error":
      flashStatus(`错误: ${ev.code}`, "error");
      break;
  }
  renderTranscript();
  renderSummary();
  updateCounters();
}

function upsertUtt(uttId, payload) {
  const existing = state.utters.get(uttId) || {};
  state.utters.set(uttId, { ...existing, ...payload, utt_id: uttId });
}

function speakerClass(spk) {
  if (!state.speakerColors.has(spk)) {
    const n = state.speakerColors.size % 8;
    state.speakerColors.set(spk, `spk-${n}`);
  }
  return state.speakerColors.get(spk);
}

function speakerLabel(spk) {
  if (!spk || spk === "unknown") return "未知";
  if (spk.startsWith("prov_")) return `临时 ${spk.slice(5)}`;
  if (spk.startsWith("S")) return `说话人 ${spk}`;
  return spk;
}

function formatTs(sec) {
  if (sec == null) return "";
  const s = Math.floor(sec % 60);
  const m = Math.floor(sec / 60) % 60;
  const h = Math.floor(sec / 3600);
  const mm = String(m).padStart(2, "0");
  const ss = String(s).padStart(2, "0");
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

// ── Transcript render ─────────────────────────────────────────
function renderTranscript() {
  const el = $("transcript");
  const showPartial = $("showPartial").checked;
  const items = [...state.utters.values()];
  if (items.length === 0) {
    el.innerHTML = `<div class="empty-state"><div class="empty-ico">◔</div><p>选择音频来源，点击"开始"。</p></div>`;
    return;
  }
  items.sort((a, b) => (a.ts_start ?? a.ts ?? 0) - (b.ts_start ?? b.ts ?? 0));

  const shouldStick = el.scrollHeight - el.clientHeight - el.scrollTop < 60;
  const frag = document.createDocumentFragment();
  for (const u of items) {
    if (u.type === "mark") {
      const div = document.createElement("div");
      div.className = "bubble mark";
      div.textContent = `⚑ ${u.label}  · ${formatTs(u.ts)}`;
      frag.appendChild(div);
      continue;
    }
    if (!u.final && !showPartial) continue;
    const div = document.createElement("div");
    const spkCls = speakerClass(u.speaker || "unknown");
    div.className = `bubble ${spkCls}${u.final ? "" : " partial"}`;
    const head = document.createElement("div");
    head.className = "bubble-head";
    const spk = document.createElement("span");
    spk.className = "speaker";
    spk.textContent = speakerLabel(u.speaker);
    spk.title = "点击重命名";
    spk.style.cursor = "pointer";
    spk.addEventListener("click", () => renameSpeaker(u.speaker));
    head.appendChild(spk);
    const ts = document.createElement("span");
    ts.className = "timestamp";
    ts.textContent = formatTs(u.ts_start);
    head.appendChild(ts);
    if (!u.final) {
      const tag = document.createElement("span");
      tag.className = "timestamp";
      tag.textContent = "· 临时";
      head.appendChild(tag);
    }
    div.appendChild(head);
    const text = document.createElement("div");
    text.className = "bubble-text";
    text.textContent = u.text || "";
    div.appendChild(text);
    frag.appendChild(div);
  }
  el.replaceChildren(frag);
  if (shouldStick) el.scrollTop = el.scrollHeight;
}

async function renameSpeaker(from) {
  if (!state.sessionId || !from) return;
  const to = prompt(`将 "${speakerLabel(from)}" 重命名为：`, from);
  if (!to || to === from) return;
  await api(`/sessions/${state.sessionId}/rename-speaker`, {
    method: "POST",
    body: JSON.stringify({ from, to }),
  });
}

// ── Summary render ────────────────────────────────────────────
function renderSummary() {
  const el = $("summaryBody");
  const s = state.summary;
  const tab = state.activeTab;

  if (!s && state.rolling.length === 0) {
    el.innerHTML = `<div class="empty-state"><div class="empty-ico">∷</div><p>会议结束后将生成结构化摘要。录制期间每 5 分钟自动更新一次滚动摘要。</p></div>`;
    return;
  }

  if (tab === "raw") {
    const md = s?.raw_markdown || s?.text || "（尚无最终摘要）";
    el.innerHTML = `<pre class="raw-markdown"></pre>`;
    el.firstChild.textContent = md;
    return;
  }

  if (!s) {
    // only rolling summaries available
    el.innerHTML = `<div class="summary-section"><h3>滚动摘要</h3></div>`;
    const sec = el.firstChild;
    for (const r of state.rolling) {
      const card = document.createElement("div");
      card.className = "rolling-card";
      const rng = document.createElement("div");
      rng.className = "rolling-range";
      rng.textContent = `${formatTs(r.range?.[0])} — ${formatTs(r.range?.[1])}`;
      const text = document.createElement("div");
      text.textContent = r.text || "";
      card.appendChild(rng);
      card.appendChild(text);
      sec.appendChild(card);
    }
    return;
  }

  if (tab === "decisions") return renderList(el, "决议", s.decisions);
  if (tab === "actions")   return renderActions(el, s.action_items);
  if (tab === "open")      return renderList(el, "未决问题", s.open_questions);

  // overview
  el.innerHTML = "";
  if (s.topics?.length)        el.appendChild(sectionTopics("议题", s.topics));
  if (s.decisions?.length)     el.appendChild(sectionList("决议", s.decisions));
  if (s.action_items?.length)  el.appendChild(sectionActions("待办", s.action_items));
  if (s.open_questions?.length) el.appendChild(sectionList("未决问题", s.open_questions));
  if (s.narrative) {
    const sec = document.createElement("div");
    sec.className = "summary-section";
    sec.innerHTML = `<h3>叙述</h3><div class="summary-narrative"></div>`;
    sec.querySelector(".summary-narrative").textContent = s.narrative;
    el.appendChild(sec);
  }
  if (state.rolling.length) {
    const sec = document.createElement("div");
    sec.className = "summary-section";
    const h = document.createElement("h3");
    h.textContent = `滚动摘要 · ${state.rolling.length}`;
    sec.appendChild(h);
    for (const r of state.rolling) {
      const card = document.createElement("div");
      card.className = "rolling-card";
      const rng = document.createElement("div");
      rng.className = "rolling-range";
      rng.textContent = `${formatTs(r.range?.[0])} — ${formatTs(r.range?.[1])}`;
      const text = document.createElement("div");
      text.textContent = r.text || "";
      card.appendChild(rng);
      card.appendChild(text);
      sec.appendChild(card);
    }
    el.appendChild(sec);
  }
}

function sectionList(title, items) {
  const sec = document.createElement("div");
  sec.className = "summary-section";
  const h = document.createElement("h3");
  h.textContent = `${title} · ${items.length}`;
  sec.appendChild(h);
  const ul = document.createElement("ul");
  for (const it of items) {
    const li = document.createElement("li");
    li.textContent = typeof it === "string" ? it : (it.text || it.title || JSON.stringify(it));
    ul.appendChild(li);
  }
  sec.appendChild(ul);
  return sec;
}

function sectionTopics(title, items) {
  const sec = document.createElement("div");
  sec.className = "summary-section";
  const h = document.createElement("h3");
  h.textContent = `${title} · ${items.length}`;
  sec.appendChild(h);
  const ul = document.createElement("ul");
  for (const t of items) {
    const li = document.createElement("li");
    if (t.title) {
      const strong = document.createElement("strong");
      strong.textContent = t.title;
      li.appendChild(strong);
    }
    if (t.summary) {
      const span = document.createElement("div");
      span.className = "muted";
      span.style.marginTop = "2px";
      span.style.fontSize = "12px";
      span.textContent = t.summary;
      li.appendChild(span);
    }
    ul.appendChild(li);
  }
  sec.appendChild(ul);
  return sec;
}

function sectionActions(title, items) {
  const sec = document.createElement("div");
  sec.className = "summary-section";
  const h = document.createElement("h3");
  h.textContent = `${title} · ${items.length}`;
  sec.appendChild(h);
  const ul = document.createElement("ul");
  for (const a of items) {
    const li = document.createElement("li");
    if (a.owner) {
      const own = document.createElement("span");
      own.className = "owner";
      own.textContent = `@${a.owner}`;
      li.appendChild(own);
    }
    li.appendChild(document.createTextNode(a.task || a.text || ""));
    if (a.due) {
      const due = document.createElement("span");
      due.className = "due";
      due.textContent = `  截止 ${a.due}`;
      li.appendChild(due);
    }
    ul.appendChild(li);
  }
  sec.appendChild(ul);
  return sec;
}

function renderList(el, title, items) {
  el.innerHTML = "";
  el.appendChild(sectionList(title, items || []));
}
function renderActions(el, items) {
  el.innerHTML = "";
  el.appendChild(sectionActions("待办", items || []));
}

// ── Counters ──────────────────────────────────────────────────
function updateCounters() {
  $("utterCount").textContent = `话轮: ${state.finals.length}`;
  $("speakerCount").textContent = `说话人: ${state.speakerColors.size}`;
}

// ── Tabs ──────────────────────────────────────────────────────
function initTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
      state.activeTab = btn.dataset.tab;
      renderSummary();
    });
  });
}

// ── Boot ──────────────────────────────────────────────────────
async function boot() {
  try {
    const cfg = await api("/api/config");
    state.wsPort = cfg.ws_port;
    state.source = cfg.audio.source;
    state.filePath = cfg.audio.file_path;
    $("backends").textContent = `ASR:${cfg.asr_backend} · LLM:${cfg.llm_backend}`;
    document.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.source === state.source);
    });
    $("filePicker").classList.toggle("hidden", state.source !== "file");
    if (state.source === "file") await refreshFiles();
  } catch (e) {
    flashStatus("配置加载失败", "error");
    console.error(e);
    return;
  }
  try {
    const s = await api("/api/status");
    if (s.running) {
      state.sessionId = s.session_id;
      state.running = true;
      $("sessionId").textContent = s.session_id;
      $("startBtn").classList.add("hidden");
      $("stopBtn").classList.remove("hidden");
      $("markBtn").disabled = false;
      setStatus("recording", "录制中");
    } else {
      setStatus("idle", "空闲");
    }
  } catch (e) { console.error(e); }

  initSegmented();
  initTabs();
  $("startBtn").addEventListener("click", startSession);
  $("stopBtn").addEventListener("click", stopSession);
  $("markBtn").addEventListener("click", markMoment);
  $("refreshFiles").addEventListener("click", refreshFiles);
  $("fileSelect").addEventListener("change", updateStartEnabled);
  $("showPartial").addEventListener("change", renderTranscript);
  $("clearTranscript").addEventListener("click", () => {
    state.utters.clear();
    renderTranscript();
  });
  updateStartEnabled();
  connectWS();
}

boot();
