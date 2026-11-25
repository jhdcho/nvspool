"""Minimal, 100%-offline baseline web chat UI served at `GET /` by `solera serve` / `solera app`.

Zero external scripts, fonts, or CDN calls: everything stays on 127.0.0.1.
Supports preloaded models with live switching, wrapper (lazy-load) startup,
per-request reasoning (Think toggle), offline local file inspection, and opt-in BYO web search.
"""

BASELINE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Solera — Local Chat</title>
<style>
  :root {
    color-scheme: light dark;
    --bg: #ffffff; --bg2: #f5f5f7; --bg3: #ebebf0; --fg: #1d1d1f; --muted: #6e6e73;
    --border: #d2d2d7; --accent: #0071e3; --accent-soft: #e6f2ff; --user: #e8f1fc;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #161618; --bg2: #222226; --bg3: #2c2c32; --fg: #f5f5f7; --muted: #98989d;
      --border: #3a3a3f; --accent: #0a84ff; --accent-soft: #142c47; --user: #1b3252;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif;
    background: var(--bg); color: var(--fg); display: flex; flex-direction: column; height: 100vh;
  }
  header {
    display: flex; align-items: center; gap: 8px; padding: 10px 16px; flex-wrap: wrap;
    border-bottom: 1px solid var(--border); background: var(--bg2);
  }
  header h1 { font-size: 15px; margin: 0 4px 0 0; font-weight: 600; }
  select, button, textarea, input[type="text"], input[type="password"] {
    font: inherit; color: var(--fg); background: var(--bg);
    border: 1px solid var(--border); border-radius: 8px;
  }
  select, header button, .pill-btn { padding: 5px 10px; font-size: 13px; cursor: pointer; }
  select:disabled, button:disabled { opacity: 0.5; cursor: default; }
  .stats { margin-left: auto; font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
  main {
    flex: 1; overflow-y: auto; padding: 20px 16px; max-width: 820px; width: 100%; margin: 0 auto;
    display: flex; flex-direction: column; gap: 14px; position: relative;
  }
  main.drag-over { outline: 2px dashed var(--accent); outline-offset: -8px; background: var(--accent-soft); }
  .empty { margin: auto; text-align: center; color: var(--muted); max-width: 480px; line-height: 1.5; }
  .empty strong { color: var(--fg); display: block; font-size: 18px; margin-bottom: 6px; }
  .msg { padding: 10px 14px; border-radius: 12px; line-height: 1.5; word-wrap: break-word; }
  .msg.user { align-self: flex-end; background: var(--user); max-width: 82%; white-space: pre-wrap; }
  .msg.assistant { align-self: flex-start; background: var(--bg2); max-width: 92%; display: flex; flex-direction: column; gap: 8px; }
  .msg.notice { align-self: center; font-size: 12px; color: var(--muted); padding: 4px 10px; }
  .msg.error { color: #ff6b6b; background: var(--bg2); white-space: pre-wrap; }
  .reply-body { white-space: pre-wrap; }
  .status-line { font-size: 12px; color: var(--muted); }
  details.thinking {
    border: 1px solid var(--border); border-radius: 8px; background: var(--bg);
    padding: 6px 10px; font-size: 13px;
  }
  details.thinking summary {
    cursor: pointer; color: var(--muted); font-weight: 500; user-select: none; list-style: none;
  }
  details.thinking summary::-webkit-details-marker { display: none; }
  details.thinking summary::before { content: "▸ "; }
  details.thinking[open] summary::before { content: "▾ "; }
  .thinking-body {
    margin-top: 6px; padding-top: 6px; border-top: 1px solid var(--border);
    white-space: pre-wrap; color: var(--muted); font-size: 12.5px; line-height: 1.45;
    max-height: 280px; overflow-y: auto;
  }
  .sources { display: flex; flex-wrap: wrap; gap: 6px; padding-top: 4px; border-top: 1px solid var(--border); }
  .source-pill {
    font-size: 12px; color: var(--accent); background: var(--bg); border: 1px solid var(--border);
    border-radius: 999px; padding: 2px 8px; text-decoration: none; max-width: 240px;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
  .source-pill:hover { border-color: var(--accent); }
  .user-files { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 6px; }
  .user-file-tag {
    font-size: 11.5px; color: var(--muted); background: var(--bg); border: 1px solid var(--border);
    border-radius: 6px; padding: 2px 7px;
  }
  footer {
    border-top: 1px solid var(--border); padding: 10px 16px 12px; background: var(--bg2);
  }
  .composer-wrap { max-width: 820px; margin: 0 auto; display: flex; flex-direction: column; gap: 8px; }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .chip {
    display: inline-flex; align-items: center; gap: 6px; font-size: 12px;
    background: var(--bg); border: 1px solid var(--border); border-radius: 999px; padding: 3px 9px;
  }
  .chip button {
    border: none; background: transparent; padding: 0 2px; font-size: 14px; line-height: 1;
    color: var(--muted); cursor: pointer;
  }
  .chip button:hover { color: var(--fg); }
  .toolbar { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .pill-btn {
    border-radius: 999px; font-size: 12.5px; padding: 4px 10px;
    display: inline-flex; align-items: center; gap: 4px;
  }
  .pill-btn.active {
    background: var(--accent-soft); border-color: var(--accent); color: var(--accent); font-weight: 500;
  }
  .icon-btn { padding: 4px 8px; font-size: 12.5px; border-radius: 999px; cursor: pointer; }
  .toolbar select { padding: 3px 7px; font-size: 12px; border-radius: 999px; }
  .hint { margin-left: auto; font-size: 11.5px; color: var(--muted); }
  form { display: flex; gap: 8px; align-items: flex-end; }
  textarea {
    flex: 1; padding: 10px 12px; resize: none; min-height: 44px; max-height: 180px; line-height: 1.4;
  }
  .send {
    background: var(--accent); color: #fff; border-color: transparent;
    padding: 10px 16px; font-weight: 500; cursor: pointer;
  }
  .stop { padding: 10px 14px; cursor: pointer; }
  dialog {
    border: 1px solid var(--border); border-radius: 12px; background: var(--bg); color: var(--fg);
    padding: 18px 20px; width: min(440px, 92vw); box-shadow: 0 12px 32px rgba(0, 0, 0, 0.25);
  }
  dialog::backdrop { background: rgba(0, 0, 0, 0.45); }
  dialog h2 { margin: 0 0 8px; font-size: 16px; }
  dialog p.note { margin: 0 0 12px; font-size: 12.5px; color: var(--muted); line-height: 1.45; }
  .field { display: flex; flex-direction: column; gap: 4px; margin-bottom: 12px; }
  .field label { font-size: 12.5px; font-weight: 500; }
  .field input, .field select { padding: 7px 10px; font-size: 13px; width: 100%; }
  .dialog-err { color: #ff6b6b; font-size: 12.5px; margin-bottom: 10px; }
  .dialog-actions { display: flex; justify-content: flex-end; gap: 8px; margin-top: 14px; }
  .dialog-actions button { padding: 7px 14px; font-size: 13px; cursor: pointer; }
  .dialog-actions .primary { background: var(--accent); color: #fff; border-color: transparent; font-weight: 500; }
</style>
</head>
<body>
<header>
  <h1>Solera</h1>
  <select id="model" title="Model and strategy"></select>
  <button id="unload" type="button" hidden title="Unload current model to free RAM">Unload</button>
  <button id="clear" type="button">New chat</button>
  <span class="stats" id="stats">Local · 127.0.0.1</span>
</header>
<main id="chat">
  <div class="empty" id="empty">
    <strong id="emptyTitle">Local MoE chat</strong>
    <span id="emptyBody">Everything runs on this Mac via <code>/v1/chat/completions</code>. Nothing leaves your machine.</span>
  </div>
</main>
<footer>
  <div class="composer-wrap">
    <div class="chips" id="fileChips" hidden></div>
    <div class="toolbar">
      <input type="file" id="fileInput" multiple hidden>
      <button type="button" class="pill-btn" id="attachBtn" title="Attach local file (text, code, CSV, DOCX, PDF — stays offline)">Attach file</button>
      <button type="button" class="pill-btn" id="thinkBtn" aria-pressed="false" title="Toggle model reasoning / thinking">Think</button>
      <button type="button" class="pill-btn" id="webBtn" aria-pressed="false" title="Toggle opt-in web search">Web</button>
      <select id="webMode" hidden title="Web search depth">
        <option value="quick">Quick</option>
        <option value="deep">Deep</option>
      </select>
      <button type="button" class="icon-btn" id="webCfgBtn" title="Configure web search provider">Web setup</button>
      <span class="hint" id="composerHint">Drop files here · stays offline</span>
    </div>
    <form id="form">
      <textarea id="input" rows="1" placeholder="Message Solera… (Enter to send, Shift+Enter for newline)"></textarea>
      <button class="stop" id="stop" type="button" hidden>Stop</button>
      <button class="send" id="send" type="submit">Send</button>
    </form>
  </div>
</footer>
<dialog id="webDialog">
  <h2>Web Search Setup (Opt-in)</h2>
  <p class="note">Web search is off by default. Configure a provider below (saved locally to <code>~/.solera/web.toml</code> with <code>0600</code> permissions) or via <code>SOLERA_WEB_PROVIDER</code>. Attached local files are never sent to search providers.</p>
  <div class="field">
    <label for="webProvider">Provider</label>
    <select id="webProvider">
      <option value="">Off (disabled)</option>
      <option value="brave">Brave Search (BYO API key)</option>
      <option value="tavily">Tavily Search (BYO API key)</option>
      <option value="exa">Exa Search (BYO API key)</option>
      <option value="searxng">SearXNG (self-hosted URL)</option>
      <option value="open">Open (Wikipedia + arXiv, no key)</option>
    </select>
  </div>
  <div class="field" id="apiKeyField" hidden>
    <label for="webApiKey">API Key</label>
    <input type="password" id="webApiKey" autocomplete="off" placeholder="Paste provider API key">
  </div>
  <div class="field" id="searxField" hidden>
    <label for="webSearxUrl">SearXNG Base URL</label>
    <input type="text" id="webSearxUrl" autocomplete="off" placeholder="localhost:8080 (include scheme)">
  </div>
  <div class="dialog-err" id="webDialogErr" hidden></div>
  <div class="dialog-actions">
    <button type="button" id="webCancel">Cancel</button>
    <button type="button" class="primary" id="webSave">Save</button>
  </div>
</dialog>
<script>
const chat = document.getElementById("chat");
const empty = document.getElementById("empty");
const emptyTitle = document.getElementById("emptyTitle");
const emptyBody = document.getElementById("emptyBody");
const modelSel = document.getElementById("model");
const unloadBtn = document.getElementById("unload");
const statsEl = document.getElementById("stats");
const input = document.getElementById("input");
const sendBtn = document.getElementById("send");
const stopBtn = document.getElementById("stop");
const form = document.getElementById("form");
const fileInput = document.getElementById("fileInput");
const attachBtn = document.getElementById("attachBtn");
const fileChips = document.getElementById("fileChips");
const thinkBtn = document.getElementById("thinkBtn");
const webBtn = document.getElementById("webBtn");
const webModeSel = document.getElementById("webMode");
const webCfgBtn = document.getElementById("webCfgBtn");
const composerHint = document.getElementById("composerHint");
const webDialog = document.getElementById("webDialog");
const webProviderSel = document.getElementById("webProvider");
const apiKeyField = document.getElementById("apiKeyField");
const webApiKeyInput = document.getElementById("webApiKey");
const searxField = document.getElementById("searxField");
const webSearxUrlInput = document.getElementById("webSearxUrl");
const webDialogErr = document.getElementById("webDialogErr");

let messages = [];
let attachedFiles = [];
let controller = null;
let switching = false;
let loadedModelName = null;
let canSwitch = false;
let chatEpoch = 0;
let autoScroll = true;
let thinkEnabled = false;
let webEnabled = false;
let webCfg = { configured: false, provider: "", has_api_key: false, searxng_url: "", source: "none" };

function isNearBottom() {
  return (chat.scrollHeight - chat.scrollTop - chat.clientHeight) < 40;
}

chat.addEventListener("scroll", () => {
  autoScroll = isNearBottom();
});

function scrollToBottom(force = false) {
  if (force || autoScroll) chat.scrollTop = chat.scrollHeight;
}

function baseName(id) {
  return (id || "").split(":")[0];
}

function fmtTokens(n) {
  return n >= 1000 ? ("~" + (n / 1000).toFixed(1) + "k tok") : ("~" + n + " tok");
}

function isSafeHttpUrl(raw) {
  try {
    const u = new URL(raw);
    return u.protocol === "http:" || u.protocol === "https:";
  } catch {
    return false;
  }
}

function resetConversation() {
  chatEpoch += 1;
  if (controller) controller.abort();
  controller = null;
  stopBtn.hidden = true;
  messages = [];
  attachedFiles = [];
  renderFileChips();
  chat.innerHTML = "";
  chat.appendChild(empty);
  empty.hidden = false;
}

function renderFileChips() {
  fileChips.innerHTML = "";
  fileChips.hidden = attachedFiles.length === 0;
  attachedFiles.forEach((f, idx) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    const lbl = document.createElement("span");
    lbl.textContent = f.name + " · " + fmtTokens(f.approx_tokens) + (f.truncated ? " (capped)" : "");
    const rm = document.createElement("button");
    rm.type = "button";
    rm.title = "Remove file";
    rm.textContent = "×";
    rm.onclick = () => { attachedFiles.splice(idx, 1); renderFileChips(); };
    chip.appendChild(lbl);
    chip.appendChild(rm);
    fileChips.appendChild(chip);
  });
}

function updateControls() {
  const busy = switching || Boolean(controller);
  const ready = Boolean(modelSel.value) && !busy;
  modelSel.disabled = busy;
  unloadBtn.disabled = busy;
  unloadBtn.hidden = !(canSwitch && loadedModelName);
  sendBtn.disabled = !ready;
  attachBtn.disabled = busy;
  thinkBtn.classList.toggle("active", thinkEnabled);
  thinkBtn.setAttribute("aria-pressed", String(thinkEnabled));
  if (!webCfg.configured) webEnabled = false;
  webBtn.classList.toggle("active", webEnabled);
  webBtn.setAttribute("aria-pressed", String(webEnabled));
  webBtn.textContent = webCfg.configured ? ("Web (" + webCfg.provider + ")") : "Web";
  webModeSel.hidden = !webEnabled;
  composerHint.textContent = webEnabled
    ? ("Web search active (" + webCfg.provider + ") · local files never leave Mac")
    : "Drop files here · stays offline";
  if (switching) {
    emptyTitle.textContent = "Loading model…";
    emptyBody.textContent = "Streaming core weights into unified memory.";
  } else if (!loadedModelName) {
    emptyTitle.textContent = "Select a model to load";
    emptyBody.textContent = modelSel.options.length > 1
      ? "Pick any installed model in the top-left menu. Only one model is held in RAM at a time."
      : "No ready models found yet. Run solera pull <model> or pass --models-dir.";
  } else {
    emptyTitle.textContent = "Local MoE chat";
    emptyBody.innerHTML = "Everything runs on this Mac via <code>/v1/chat/completions</code>. Nothing leaves your machine unless you enable Web.";
  }
}

async function refreshWebConfig() {
  try {
    const r = await fetch("/v1/web/config");
    if (r.ok) {
      webCfg = await r.json();
      if (!webCfg.configured) webEnabled = false;
      updateControls();
    }
  } catch {}
}

async function refreshMeta() {
  if (switching) return;
  try {
    const [mRes, sRes] = await Promise.all([fetch("/v1/models"), fetch("/stats")]);
    const s = sRes.ok ? await sRes.json() : null;
    if (s) {
      loadedModelName = s.model ? baseName(s.model) : null;
      canSwitch = Boolean(s.can_switch);
    }
    if (mRes.ok) {
      const m = await mRes.json();
      const items = m.data || [];
      const cur = (loadedModelName && baseName(modelSel.value) === loadedModelName) ? modelSel.value : "";
      modelSel.innerHTML = "";
      if (!loadedModelName) {
        const ph = document.createElement("option");
        ph.value = "";
        ph.textContent = items.length ? "Select a model to load…" : "No models found";
        modelSel.appendChild(ph);
      }
      const groups = new Map();
      for (const item of items) {
        const gname = item.model_name || baseName(item.id);
        if (!groups.has(gname)) groups.set(gname, { loaded: Boolean(item.loaded), storage: item.storage, items: [] });
        groups.get(gname).items.push(item);
      }
      if (groups.size > 1) {
        for (const [gname, g] of groups) {
          const og = document.createElement("optgroup");
          og.label = gname + (g.loaded ? " · loaded" : (g.storage === "shared" ? " · shared" : ""));
          for (const item of g.items) {
            const opt = document.createElement("option");
            opt.value = item.id; opt.textContent = item.id;
            og.appendChild(opt);
          }
          modelSel.appendChild(og);
        }
      } else {
        for (const item of items) {
          const opt = document.createElement("option");
          opt.value = item.id; opt.textContent = item.id;
          modelSel.appendChild(opt);
        }
      }
      const want = cur || (s && s.model);
      if (want && [...modelSel.options].some(o => o.value === want)) modelSel.value = want;
      else if (!loadedModelName) modelSel.value = "";
    }
    if (s) {
      const parts = [];
      if (s.loading) {
        parts.push("Loading " + s.loading + "…");
      } else if (!s.model) {
        parts.push("No model loaded");
      }
      if (typeof s.phys_footprint_gb === "number") parts.push(s.phys_footprint_gb.toFixed(1) + " GB RAM");
      const dec = (s.last_request && typeof s.last_request.decode_tok_s === "number") ? s.last_request.decode_tok_s : s.decode_tok_s;
      if (typeof dec === "number" && dec > 0 && s.model) parts.push(dec.toFixed(1) + " tok/s");
      if (s.busy && !s.loading) parts.push("busy");
      statsEl.textContent = parts.length ? parts.join(" · ") : "Ready · 127.0.0.1";
    }
    updateControls();
  } catch {}
}

function appendBubble(role, text, forceScroll = false, files = null) {
  if (empty) empty.hidden = true;
  const el = document.createElement("div");
  el.className = "msg " + role;
  if (files && files.length) {
    const tagRow = document.createElement("div");
    tagRow.className = "user-files";
    for (const f of files) {
      const tag = document.createElement("span");
      tag.className = "user-file-tag";
      tag.textContent = f.name + " (" + fmtTokens(f.approx_tokens) + ")";
      tagRow.appendChild(tag);
    }
    el.appendChild(tagRow);
    const body = document.createElement("div");
    body.textContent = text;
    el.appendChild(body);
  } else {
    el.textContent = text;
  }
  chat.appendChild(el);
  scrollToBottom(forceScroll);
  return el;
}

function createAssistantBubble() {
  if (empty) empty.hidden = true;
  const el = document.createElement("div");
  el.className = "msg assistant";
  const statusEl = document.createElement("div");
  statusEl.className = "status-line";
  statusEl.hidden = true;
  const thinkDetails = document.createElement("details");
  thinkDetails.className = "thinking";
  thinkDetails.hidden = true;
  thinkDetails.open = true;
  const thinkSummary = document.createElement("summary");
  thinkSummary.textContent = "Thinking…";
  const thinkBody = document.createElement("div");
  thinkBody.className = "thinking-body";
  thinkDetails.appendChild(thinkSummary);
  thinkDetails.appendChild(thinkBody);
  const bodyEl = document.createElement("div");
  bodyEl.className = "reply-body";
  bodyEl.textContent = "…";
  const sourcesEl = document.createElement("div");
  sourcesEl.className = "sources";
  sourcesEl.hidden = true;
  el.appendChild(statusEl);
  el.appendChild(thinkDetails);
  el.appendChild(bodyEl);
  el.appendChild(sourcesEl);
  chat.appendChild(el);
  scrollToBottom(true);
  return { el, statusEl, thinkDetails, thinkSummary, thinkBody, bodyEl, sourcesEl };
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const res = String(reader.result || "");
      const idx = res.indexOf(",");
      resolve(idx >= 0 ? res.slice(idx + 1) : res);
    };
    reader.onerror = () => reject(new Error("could not read " + file.name));
    reader.readAsDataURL(file);
  });
}

async function handleFiles(fileList) {
  for (const file of Array.from(fileList || [])) {
    try {
      const b64 = await fileToBase64(file);
      const res = await fetch("/v1/files/extract", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: file.name, content_base64: b64 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error((data.error && data.error.message) || ("HTTP " + res.status));
      attachedFiles.push(data);
      renderFileChips();
    } catch (err) {
      appendBubble("error", "Could not attach " + file.name + ": " + (err.message || err), true);
    }
  }
}

attachBtn.onclick = () => fileInput.click();
fileInput.onchange = async () => {
  const list = fileInput.files;
  if (list && list.length) await handleFiles(list);
  fileInput.value = "";
};

chat.addEventListener("dragover", (e) => { e.preventDefault(); chat.classList.add("drag-over"); });
chat.addEventListener("dragleave", () => chat.classList.remove("drag-over"));
chat.addEventListener("drop", async (e) => {
  e.preventDefault();
  chat.classList.remove("drag-over");
  if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
    await handleFiles(e.dataTransfer.files);
  }
});

thinkBtn.onclick = () => {
  thinkEnabled = !thinkEnabled;
  updateControls();
};

function syncWebDialogFields() {
  const p = webProviderSel.value;
  apiKeyField.hidden = !["brave", "tavily", "exa"].includes(p);
  searxField.hidden = p !== "searxng";
  webApiKeyInput.placeholder = (webCfg.has_api_key && webCfg.provider === p)
    ? "Leave blank to keep saved key"
    : "Paste provider API key";
}

function openWebDialog() {
  webDialogErr.hidden = true;
  webProviderSel.value = webCfg.provider || "";
  webApiKeyInput.value = "";
  webSearxUrlInput.value = webCfg.searxng_url || "";
  syncWebDialogFields();
  webDialog.showModal();
}

webProviderSel.addEventListener("change", syncWebDialogFields);
document.getElementById("webCancel").onclick = () => webDialog.close();
webCfgBtn.onclick = openWebDialog;

webBtn.onclick = () => {
  if (!webCfg.configured) {
    openWebDialog();
    return;
  }
  webEnabled = !webEnabled;
  updateControls();
};

document.getElementById("webSave").onclick = async () => {
  webDialogErr.hidden = true;
  try {
    const res = await fetch("/v1/web/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider: webProviderSel.value,
        api_key: webApiKeyInput.value,
        searxng_url: webSearxUrlInput.value,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error((data.error && data.error.message) || ("HTTP " + res.status));
    webCfg = data;
    webEnabled = Boolean(webCfg.configured);
    updateControls();
    webDialog.close();
  } catch (err) {
    webDialogErr.textContent = String(err.message || err);
    webDialogErr.hidden = false;
  }
};

modelSel.addEventListener("change", async () => {
  const chosen = modelSel.value;
  if (!chosen || switching || controller) return;
  const nextBase = baseName(chosen);
  const changingModel = nextBase !== loadedModelName;
  switching = true;
  if (changingModel && messages.length) resetConversation();
  statsEl.textContent = changingModel ? ("Loading " + nextBase + "…") : ("Switching to " + chosen + "…");
  updateControls();
  try {
    const res = await fetch("/v1/models/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: chosen }),
    });
    if (!res.ok) {
      let msg = "HTTP " + res.status;
      try { const j = await res.json(); msg = (j.error && j.error.message) || msg; } catch {}
      throw new Error(msg);
    }
    const s = await res.json();
    loadedModelName = s.model ? baseName(s.model) : nextBase;
  } catch (err) {
    appendBubble("error", "Could not load " + chosen + ": " + (err.message || err));
  } finally {
    switching = false;
    await refreshMeta();
  }
});

unloadBtn.addEventListener("click", async () => {
  if (switching || controller || !loadedModelName) return;
  switching = true;
  statsEl.textContent = "Unloading " + loadedModelName + "…";
  updateControls();
  try {
    await fetch("/v1/models/unload", { method: "POST" });
    loadedModelName = null;
    resetConversation();
  } catch (err) {
    appendBubble("error", "Unload failed: " + (err.message || err));
  } finally {
    switching = false;
    await refreshMeta();
  }
});

document.getElementById("clear").onclick = () => {
  resetConversation();
  updateControls();
};

stopBtn.onclick = () => { if (controller) controller.abort(); };

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault();
    form.requestSubmit();
  }
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if ((!text && !attachedFiles.length) || controller || switching || !modelSel.value) return;
  const filesForTurn = attachedFiles.slice();
  attachedFiles = [];
  renderFileChips();
  input.value = "";
  const epoch = chatEpoch;
  autoScroll = true;

  let promptContent = text;
  if (filesForTurn.length) {
    const blocks = filesForTurn.map(f => '<file name="' + f.name + '">\\n' + f.text + '\\n</file>');
    promptContent = blocks.join("\\n\\n") + (text ? ("\\n\\n" + text) : "\\n\\nSummarize and inspect the attached file(s).");
  }
  messages.push({ role: "user", content: promptContent });
  appendBubble("user", text || "Inspect attached file(s)", true, filesForTurn);

  const ui = createAssistantBubble();
  let replyText = "";
  let reasoningText = "";
  const ctrl = new AbortController();
  controller = ctrl;
  stopBtn.hidden = false;
  updateControls();
  try {
    const payload = {
      model: modelSel.value || undefined,
      messages,
      stream: true,
      thinking: thinkEnabled,
    };
    if (webEnabled) {
      payload.web = true;
      payload.web_mode = webModeSel.value || "quick";
    }
    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: ctrl.signal,
    });
    if (!res.ok) {
      let msg = "HTTP " + res.status;
      try { const j = await res.json(); msg = (j.error && j.error.message) || msg; } catch {}
      throw new Error(msg);
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done || epoch !== chatEpoch) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split("\\n");
      buf = lines.pop() || "";
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const raw = line.slice(6).trim();
        if (raw === "[DONE]") continue;
        const obj = JSON.parse(raw);
        if (obj.error) throw new Error(obj.error.message || "server error");
        if (obj.solera_status && epoch === chatEpoch) {
          ui.statusEl.hidden = false;
          ui.statusEl.textContent = obj.solera_status.detail || obj.solera_status.stage || "";
          scrollToBottom();
        }
        if (Array.isArray(obj.solera_sources) && obj.solera_sources.length && epoch === chatEpoch) {
          ui.sourcesEl.innerHTML = "";
          for (const src of obj.solera_sources) {
            if (!src.url || !isSafeHttpUrl(src.url)) continue;
            const a = document.createElement("a");
            a.className = "source-pill";
            a.href = src.url;
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            a.title = src.title || src.url;
            a.textContent = "[" + src.num + "] " + (src.domain || src.title || src.url);
            ui.sourcesEl.appendChild(a);
          }
          ui.sourcesEl.hidden = ui.sourcesEl.children.length === 0;
        }
        const d = obj.choices?.[0]?.delta;
        if (d && d.reasoning_content && epoch === chatEpoch) {
          reasoningText += d.reasoning_content;
          ui.thinkDetails.hidden = false;
          ui.thinkBody.textContent = reasoningText;
          if (!replyText) ui.bodyEl.textContent = "";
          scrollToBottom();
        }
        if (d && d.content && epoch === chatEpoch) {
          if (!replyText && reasoningText) {
            ui.thinkSummary.textContent = "Thought";
          }
          if (!replyText) ui.statusEl.hidden = true;
          replyText += d.content;
          ui.bodyEl.textContent = replyText;
          scrollToBottom();
        }
      }
    }
    if (epoch === chatEpoch) {
      if (reasoningText) ui.thinkSummary.textContent = "Thought";
      ui.statusEl.hidden = true;
      if (!replyText && !reasoningText) ui.bodyEl.textContent = "";
      messages.push({ role: "assistant", content: replyText });
    }
  } catch (err) {
    if (epoch !== chatEpoch) return;
    if (err.name !== "AbortError") {
      ui.el.className = "msg error";
      ui.el.textContent = String(err.message || err);
    } else if (replyText) {
      messages.push({ role: "assistant", content: replyText });
    }
  } finally {
    if (epoch === chatEpoch) {
      controller = null;
      stopBtn.hidden = true;
      updateControls();
      refreshMeta();
    }
  }
});

refreshMeta();
refreshWebConfig();
setInterval(refreshMeta, 5000);
</script>
</body>
</html>
"""
