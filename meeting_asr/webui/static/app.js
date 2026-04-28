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
  audioUrl: null,
  audioSessionId: null,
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
    state.audioUrl = null;
    state.audioSessionId = null;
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
    setAudioSession(state.sessionId);
    if (state.activeTab === "raw") renderSummary();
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
// Coalesce renders into the next animation frame. Partials and finals arrive
// ~1-2/sec; doing a full rebuild per event causes a visible flicker (and
// blows away text selection). rAF batching means at most one rebuild per
// paint, regardless of how many events arrive in the same tick.
let _rafTranscript = 0;
let _rafSummary = 0;
function scheduleTranscript() {
  if (_rafTranscript) return;
  _rafTranscript = requestAnimationFrame(() => {
    _rafTranscript = 0;
    renderTranscript();
  });
}
function scheduleSummary() {
  if (_rafSummary) return;
  _rafSummary = requestAnimationFrame(() => {
    _rafSummary = 0;
    renderSummary();
  });
}

function handleEvent(ev) {
  state.evtCount++;
  $("evtCount").textContent = `事件: ${state.evtCount}`;

  let needTranscript = false;
  let needSummary = false;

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
      needTranscript = true;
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
      needTranscript = true;
      // 原文 tab reads from finals, so keep it in sync while recording.
      if (state.activeTab === "raw") needSummary = true;
      break;
    case "speaker_remap":
      // Carry the existing color slot onto the new id so the bubble doesn't
      // suddenly change hue when a speaker is renamed (or recluster aliases
      // one centroid to another).
      if (ev.from && state.speakerColors.has(ev.from) && !state.speakerColors.has(ev.to)) {
        state.speakerColors.set(ev.to, state.speakerColors.get(ev.from));
      }
      // Recluster emits from="(multiple)" with affected_utts; observation-end
      // and user_rename emit a concrete from → to. Handle both.
      if (Array.isArray(ev.affected_utts) && ev.affected_utts.length) {
        const set = new Set(ev.affected_utts);
        for (const u of state.utters.values()) {
          if (set.has(u.utt_id)) u.speaker = ev.to;
        }
        for (const f of state.finals) if (set.has(f.utt_id)) f.speaker = ev.to;
      } else if (ev.from) {
        for (const u of state.utters.values()) {
          if (u.speaker === ev.from) u.speaker = ev.to;
        }
        for (const f of state.finals) if (f.speaker === ev.from) f.speaker = ev.to;
      }
      needTranscript = true;
      needSummary = true;
      break;
    case "mark":
      state.utters.set(`__mark_${state.evtCount}`, {
        type: "mark",
        label: ev.label,
        ts: ev.ts ?? 0,
      });
      needTranscript = true;
      break;
    case "rolling_summary":
      state.rolling.push(ev);
      needSummary = true;
      break;
    case "summary":
    case "final_summary":
      state.summary = ev;
      needSummary = true;
      break;
    case "session_end":
      if (ev.artifacts?.audio_wav) setAudioSession(ev.session_id || state.sessionId);
      if (state.activeTab === "raw") needSummary = true;
      break;
    case "error":
      flashStatus(`错误: ${ev.code}`, "error");
      break;
  }
  if (needTranscript) scheduleTranscript();
  if (needSummary) scheduleSummary();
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

// A "system" id is a placeholder generated by the diarizer: prov_*, spk_*,
// or "unknown". Anything else is treated as a user-provided name and shown
// verbatim.
function isSystemSpeakerId(spk) {
  return !spk || spk === "unknown" || /^(prov|spk)_/.test(spk);
}

function speakerLabel(spk) {
  if (!spk || spk === "unknown") return "未知";
  if (spk.startsWith("prov_")) return `临时 ${spk.slice(5)}`;
  if (/^spk_/.test(spk)) return `说话人 ${spk.slice(4)}`;
  // User-renamed: show verbatim.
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

function setAudioSession(sessionId) {
  if (!sessionId) return;
  state.audioSessionId = sessionId;
  state.audioUrl = `/sessions/${encodeURIComponent(sessionId)}/audio`;
}

function seekAudio(sec) {
  const audio = $("sessionAudio");
  if (!audio || sec == null || !Number.isFinite(sec)) return;
  audio.currentTime = Math.max(0, sec - 0.15);
  const p = audio.play();
  if (p && typeof p.catch === "function") p.catch(() => {});
}

// ── Transcript render ─────────────────────────────────────────
// Keyed diff render: we reuse existing bubble DOM nodes across updates
// instead of rebuilding the list. Without this, the CSS `fadeInUp` animation
// on `.bubble` re-fires on every partial (~1-2/sec) and causes the whole
// transcript to flicker.
const _bubbleEls = new Map(); // key -> { node, refs }

function _keyFor(u) {
  if (u.type === "mark") {
    u.__key ||= `__m_${u.ts}_${u.label}`;
    return u.__key;
  }
  return u.utt_id;
}

function _buildBubble(u) {
  if (u.type === "mark") {
    const div = document.createElement("div");
    div.className = "bubble mark";
    div.textContent = `⚑ ${u.label}  · ${formatTs(u.ts)}`;
    return { node: div, refs: {} };
  }
  const div = document.createElement("div");
  const head = document.createElement("div");
  head.className = "bubble-head";
  const spk = document.createElement("span");
  spk.className = "speaker";
  spk.title = "点击重命名";
  spk.style.cursor = "pointer";
  spk.addEventListener("click", () => renameSpeaker(state.utters.get(u.utt_id)?.speaker));
  head.appendChild(spk);
  const ts = document.createElement("span");
  ts.className = "timestamp";
  head.appendChild(ts);
  const partialTag = document.createElement("span");
  partialTag.className = "timestamp";
  partialTag.textContent = "· 临时";
  head.appendChild(partialTag);
  div.appendChild(head);
  const text = document.createElement("div");
  text.className = "bubble-text";
  div.appendChild(text);
  return { node: div, refs: { spk, ts, partialTag, text } };
}

function _updateBubble(entry, u) {
  const { node, refs } = entry;
  if (u.type === "mark") return;
  const spkCls = speakerClass(u.speaker || "unknown");
  const wantClass = `bubble ${spkCls}${u.final ? "" : " partial"}`;
  if (node.className !== wantClass) node.className = wantClass;
  const spkLabel = speakerLabel(u.speaker);
  if (refs.spk.textContent !== spkLabel) refs.spk.textContent = spkLabel;
  const tsText = formatTs(u.ts_start);
  if (refs.ts.textContent !== tsText) refs.ts.textContent = tsText;
  const wantTagDisplay = u.final ? "none" : "";
  if (refs.partialTag.style.display !== wantTagDisplay) refs.partialTag.style.display = wantTagDisplay;
  const txt = u.text || "";
  if (refs.text.textContent !== txt) refs.text.textContent = txt;
}

function renderTranscript() {
  const el = $("transcript");
  const showPartial = $("showPartial").checked;
  const items = [...state.utters.values()]
    .sort((a, b) => (a.ts_start ?? a.ts ?? 0) - (b.ts_start ?? b.ts ?? 0));
  if (items.length === 0) {
    if (!el.firstChild?.classList?.contains("empty-state")) {
      el.innerHTML = `<div class="empty-state"><div class="empty-ico">◔</div><p>选择音频来源，点击"开始"。</p></div>`;
    }
    _bubbleEls.clear();
    return;
  }
  if (el.firstChild?.classList?.contains("empty-state")) el.innerHTML = "";

  const shouldStick = el.scrollHeight - el.clientHeight - el.scrollTop < 60;
  const visible = items.filter((u) => u.type === "mark" || u.final || showPartial);
  const seen = new Set();
  let prev = null;
  for (const u of visible) {
    const key = _keyFor(u);
    seen.add(key);
    let entry = _bubbleEls.get(key);
    if (!entry) {
      entry = _buildBubble(u);
      _bubbleEls.set(key, entry);
    }
    _updateBubble(entry, u);
    const expected = prev ? prev.nextSibling : el.firstChild;
    if (expected !== entry.node) el.insertBefore(entry.node, expected);
    prev = entry.node;
  }
  for (const [k, entry] of _bubbleEls) {
    if (!seen.has(k)) {
      entry.node.remove();
      _bubbleEls.delete(k);
    }
  }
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

  if (tab === "raw") {
    // Raw dialogue comes from finals, not from summary — show live during recording.
    renderDialogueInto(el);
    return;
  }

  if (!s && state.rolling.length === 0) {
    el.innerHTML = `<div class="empty-state"><div class="empty-ico">∷</div><p>会议结束后将生成结构化摘要。录制期间每 5 分钟自动更新一次滚动摘要。</p></div>`;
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
  if (tab === "digest")    return renderDigest(el, s);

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

// Executive-summary "总结" tab — competitor parity (DingTalk / iFlytek
// listen): one-line gist + dense paragraph + key bullets, all from a single
// LLM call at session end (`s.digest_*` fields).
function renderDigest(el, s) {
  el.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.className = "digest";

  const meta = document.createElement("div");
  meta.className = "digest-meta";
  const dur = s?.duration_sec ?? 0;
  const m = Math.floor(dur / 60), sec = Math.floor(dur % 60);
  const parts = (s?.participants || []).length;
  const decN = (s?.decisions || []).length;
  const actN = (s?.action_items || []).length;
  meta.innerHTML = `
    <span><strong>${m}</strong>m<strong>${sec}</strong>s</span>
    <span><strong>${parts}</strong> 人</span>
    <span><strong>${decN}</strong> 项决议</span>
    <span><strong>${actN}</strong> 项待办</span>`;
  wrap.appendChild(meta);

  if (s?.digest_gist) {
    const gist = document.createElement("div");
    gist.className = "digest-gist";
    gist.textContent = s.digest_gist;
    wrap.appendChild(gist);
  }

  if (s?.digest_executive) {
    const sec1 = document.createElement("div");
    sec1.className = "digest-section";
    sec1.innerHTML = `<h3>执行摘要</h3>`;
    const p = document.createElement("p");
    p.className = "digest-exec";
    p.textContent = s.digest_executive;
    sec1.appendChild(p);
    wrap.appendChild(sec1);
  }

  const hi = s?.digest_highlights || [];
  if (hi.length) {
    const sec2 = document.createElement("div");
    sec2.className = "digest-section";
    sec2.innerHTML = `<h3>关键要点</h3>`;
    const ul = document.createElement("ul");
    ul.className = "digest-highlights";
    for (const t of hi) {
      const li = document.createElement("li");
      li.textContent = t;
      ul.appendChild(li);
    }
    sec2.appendChild(ul);
    wrap.appendChild(sec2);
  }

  if (!s?.digest_gist && !s?.digest_executive && !hi.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.innerHTML = `<div class="empty-ico">∷</div><p>会议结束后将生成整体摘要。</p>`;
    wrap.appendChild(empty);
  }

  el.appendChild(wrap);
}

// Dialogue-form raw transcript: uses the same live finals state the left panel
// renders, flattened in time order and grouped by consecutive same speaker.
// Returns a list of turns: [{ label, cls, text, raw }, ...]
function computeDialogueTurns() {
  const finals = [...state.utters.values()]
    .filter((u) => u.final && u.text)
    .sort((a, b) => (a.ts_start ?? 0) - (b.ts_start ?? 0));
  if (!finals.length) return [];
  // System ids (prov_N, spk_N) are numbered by first-appearance order as
  // 对话人N; user-renamed speakers are shown verbatim. unknown stays 未知.
  const numByRaw = new Map();
  const labelFor = (raw) => {
    if (!raw || raw === "unknown") return { label: "未知", cls: "spk-unknown" };
    if (!isSystemSpeakerId(raw)) {
      return { label: raw, cls: speakerClass(raw) };
    }
    if (!numByRaw.has(raw)) numByRaw.set(raw, numByRaw.size + 1);
    return { label: `对话人${numByRaw.get(raw)}`, cls: speakerClass(raw) };
  };
  const turns = [];
  let cur = null;
  for (const u of finals) {
    const { label, cls } = labelFor(u.speaker);
    if (!cur || cur.label !== label) {
      cur = {
        label,
        cls,
        text: u.text,
        raw: u.speaker,
        ts_start: u.ts_start,
        ts_end: u.ts_end,
      };
      turns.push(cur);
    } else {
      cur.text += u.text;
      cur.ts_end = u.ts_end ?? cur.ts_end;
    }
  }
  return turns;
}

function renderDialogueInto(el) {
  const turns = computeDialogueTurns();
  if (!turns.length) {
    el.innerHTML = `<div class="empty-state"><div class="empty-ico">◔</div><p>尚无转写内容。</p></div>`;
    return;
  }
  const frag = document.createDocumentFragment();
  const wrap = document.createElement("div");
  wrap.className = "dialog";

  const audioBar = document.createElement("div");
  audioBar.className = "dialog-audio";
  const audio = document.createElement("audio");
  audio.id = "sessionAudio";
  audio.controls = true;
  audio.preload = "metadata";
  if (state.audioUrl) audio.src = state.audioUrl;
  audioBar.appendChild(audio);

  const save = document.createElement("a");
  save.className = `audio-save${state.audioUrl ? "" : " disabled"}`;
  save.textContent = "保存音频";
  if (state.audioUrl) {
    save.href = state.audioUrl;
    save.download = `${state.audioSessionId || state.sessionId || "meeting"}.wav`;
  } else {
    save.href = "#";
    save.addEventListener("click", (ev) => ev.preventDefault());
    save.title = state.running ? "停止录制后可保存音频" : "当前会话暂无音频文件";
  }
  audioBar.appendChild(save);

  const hint = document.createElement("div");
  hint.className = "audio-hint";
  hint.textContent = state.audioUrl ? "点击原文可跳转播放" : "停止录制后可回放并保存音频";
  audioBar.appendChild(hint);
  wrap.appendChild(audioBar);

  for (const t of turns) {
    const turn = document.createElement("div");
    turn.className = `dialog-turn ${t.cls}`;
    if (state.audioUrl && t.ts_start != null) {
      turn.classList.add("seekable");
      turn.title = `跳转到 ${formatTs(t.ts_start)}`;
      turn.addEventListener("click", () => seekAudio(t.ts_start));
    }
    const meta = document.createElement("div");
    meta.className = "dialog-meta";
    const spk = document.createElement("div");
    spk.className = "dialog-speaker";
    spk.textContent = t.label;
    spk.title = "点击重命名";
    spk.style.cursor = "pointer";
    spk.addEventListener("click", (ev) => {
      ev.stopPropagation();
      renameSpeaker(t.raw);
    });
    meta.appendChild(spk);
    const ts = document.createElement("button");
    ts.className = "dialog-time";
    ts.type = "button";
    ts.textContent = `${formatTs(t.ts_start)}${t.ts_end != null ? ` — ${formatTs(t.ts_end)}` : ""}`;
    ts.disabled = !state.audioUrl || t.ts_start == null;
    ts.title = ts.disabled ? "停止录制后可跳转" : "跳转播放";
    ts.addEventListener("click", (ev) => {
      ev.stopPropagation();
      seekAudio(t.ts_start);
    });
    meta.appendChild(ts);
    const txt = document.createElement("div");
    txt.className = "dialog-text";
    txt.textContent = t.text;
    turn.appendChild(meta);
    turn.appendChild(txt);
    wrap.appendChild(turn);
  }
  frag.appendChild(wrap);
  el.replaceChildren(frag);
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
