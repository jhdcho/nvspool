"""Minimal, 100%-offline baseline web chat UI served at `GET /` by `nvspool serve` / `nvspool app`.

Zero external scripts, fonts, or CDN calls: everything stays on 127.0.0.1.
Supports preloaded models with live switching (preserving chat context), wrapper (lazy-load)
startup, local chat history sidebar, per-request reasoning with sticky-bottom scroll,
offline local file inspection, and opt-in BYO web search.
"""

BASELINE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NVSpool — Local Chat</title>
<style>
  :root {
    color-scheme: light dark;
    --bg: #ffffff; --bg2: #f5f5f7; --bg3: #e9e9ee; --fg: #1d1d1f; --muted: #6e6e73;
    --border: #d2d2d7; --accent: #0071e3; --accent-soft: #e6f2ff; --user: #e8f1fc;
    --ok: #28a745; --danger: #d93025;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #161618; --bg2: #202024; --bg3: #2b2b31; --fg: #f5f5f7; --muted: #98989d;
      --border: #38383e; --accent: #0a84ff; --accent-soft: #142c47; --user: #1b3252;
      --ok: #30d158; --danger: #ff6b6b;
    }
  }
  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif;
    background: var(--bg); color: var(--fg); display: flex; height: 100vh; overflow: hidden;
  }
  select, button, textarea, input[type="text"], input[type="password"], input[type="number"] {
    font: inherit; color: var(--fg); background: var(--bg);
    border: 1px solid var(--border); border-radius: 8px;
  }
  select:disabled, button:disabled { opacity: 0.48; cursor: default; }

  /* Sidebar (chat history) */
  aside.sidebar {
    width: 256px; flex-shrink: 0; display: flex; flex-direction: column;
    background: var(--bg2); border-right: 1px solid var(--border); height: 100vh;
  }
  aside.sidebar.collapsed { display: none; }
  .sidebar-top {
    padding: 10px 12px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; gap: 8px;
  }
  .new-chat-btn {
    flex: 1; height: 32px; padding: 0 12px; font-size: 13px; font-weight: 500;
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    border-radius: 8px; cursor: pointer; background: var(--bg);
  }
  .new-chat-btn:hover:not(:disabled) { background: var(--bg3); }
  .history-list {
    flex: 1; overflow-y: auto; padding: 8px; display: flex; flex-direction: column; gap: 2px;
  }
  .history-empty {
    padding: 18px 12px; font-size: 12.5px; color: var(--muted); text-align: center; line-height: 1.45;
  }
  .history-item {
    display: flex; align-items: center; gap: 6px; padding: 7px 9px; border-radius: 8px;
    cursor: pointer; border: 1px solid transparent; min-width: 0;
  }
  .history-item:hover { background: var(--bg3); }
  .history-item.active { background: var(--accent-soft); border-color: var(--accent); }
  .history-meta { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 2px; }
  .history-title {
    font-size: 13px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .history-sub {
    font-size: 11px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .history-del {
    border: none; background: transparent; color: var(--muted); width: 22px; height: 22px;
    padding: 0; border-radius: 6px; font-size: 15px; line-height: 1; cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center;
    opacity: 0; flex-shrink: 0;
  }
  .history-item:hover .history-del, .history-item.active .history-del { opacity: 0.8; }
  .history-del:hover { opacity: 1; background: var(--bg); color: var(--danger); }
  .history-title-row { display: flex; align-items: center; gap: 6px; min-width: 0; }
  .history-live-dot {
    width: 7px; height: 7px; border-radius: 50%; background: var(--accent); flex-shrink: 0;
    animation: nvspoolPulse 1.2s ease-in-out infinite;
  }
  @keyframes nvspoolPulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.35; transform: scale(0.8); }
  }
  .sidebar-bottom {
    padding: 10px 12px; border-top: 1px solid var(--border);
  }
  .settings-btn {
    width: 100%; height: 34px; padding: 0 10px; font-size: 13px; font-weight: 500;
    display: inline-flex; align-items: center; justify-content: space-between; gap: 8px;
    border-radius: 8px; cursor: pointer; background: var(--bg);
  }
  .settings-btn:hover { background: var(--bg3); }
  .settings-left { display: inline-flex; align-items: center; gap: 7px; }
  .settings-sub { font-size: 11.5px; color: var(--muted); font-weight: 400; }

  /* Main workspace */
  .workspace {
    flex: 1; min-width: 0; display: flex; flex-direction: column; height: 100vh;
  }
  header {
    display: flex; align-items: center; gap: 8px; padding: 9px 14px; flex-wrap: wrap;
    border-bottom: 1px solid var(--border); background: var(--bg2);
  }
  header h1 { font-size: 15px; margin: 0 4px 0 0; font-weight: 600; }
  header select, header button {
    height: 30px; padding: 0 10px; font-size: 13px; line-height: 1; cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center;
  }
  .sidebar-toggle { width: 30px; padding: 0 !important; font-size: 15px !important; }
  .stats { margin-left: auto; font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }

  main {
    flex: 1; overflow-y: auto; padding: 20px 16px; max-width: 840px; width: 100%; margin: 0 auto;
    display: flex; flex-direction: column; gap: 14px; position: relative;
  }
  main.drag-over { outline: 2px dashed var(--accent); outline-offset: -8px; background: var(--accent-soft); }
  .empty { margin: auto; text-align: center; color: var(--muted); max-width: 480px; line-height: 1.5; }
  .empty strong { color: var(--fg); display: block; font-size: 18px; margin-bottom: 6px; }
  .msg { padding: 10px 14px; border-radius: 12px; line-height: 1.5; word-wrap: break-word; }
  .msg.user { align-self: flex-end; background: var(--user); max-width: 82%; white-space: pre-wrap; }
  .msg.assistant {
    align-self: flex-start; background: var(--bg2); max-width: 92%;
    display: flex; flex-direction: column; gap: 8px;
  }
  .msg.notice { align-self: center; font-size: 12px; color: var(--muted); padding: 3px 10px; }
  .msg.error { color: var(--danger); background: var(--bg2); white-space: pre-wrap; align-self: flex-start; max-width: 92%; }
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
    max-height: 260px; overflow-y: auto;
  }
  .sources {
    display: flex; flex-wrap: wrap; gap: 6px; padding-top: 6px; border-top: 1px solid var(--border);
  }
  .msg-stats {
    font-size: 11.5px; color: var(--muted); font-variant-numeric: tabular-nums;
    padding-top: 4px; border-top: 1px solid var(--border); opacity: 0.88;
  }
  .source-pill {
    display: inline-flex; align-items: center; height: 24px; line-height: 1;
    font-size: 12px; color: var(--accent); background: var(--bg); border: 1px solid var(--border);
    border-radius: 999px; padding: 0 9px; text-decoration: none; max-width: 240px;
  }
  .source-pill span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .source-pill:hover { border-color: var(--accent); }
  .user-files { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 6px; }
  .user-file-tag {
    display: inline-flex; align-items: center; height: 22px; line-height: 1;
    font-size: 11.5px; color: var(--muted); background: var(--bg); border: 1px solid var(--border);
    border-radius: 6px; padding: 0 7px; max-width: 240px;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }

  /* Unified bottom composer (Claude / ChatGPT style) */
  footer {
    padding: 8px 16px 14px; background: var(--bg);
  }
  .composer-card {
    max-width: 840px; margin: 0 auto; border: 1px solid var(--border); border-radius: 16px;
    background: var(--bg2); padding: 8px 10px 8px 12px;
    display: flex; flex-direction: column; gap: 6px;
    transition: border-color 0.12s ease;
  }
  .composer-card:focus-within { border-color: var(--accent); }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; padding-bottom: 2px; }
  .chip {
    display: inline-flex; align-items: center; gap: 6px; height: 26px; max-width: 260px;
    font-size: 12px; line-height: 1; background: var(--bg); border: 1px solid var(--border);
    border-radius: 999px; padding: 0 6px 0 10px;
  }
  .chip-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .chip button {
    border: none; background: transparent; width: 18px; height: 18px; padding: 0;
    font-size: 14px; line-height: 1; color: var(--muted); cursor: pointer; border-radius: 999px;
    display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
  }
  .chip button:hover { background: var(--bg3); color: var(--fg); }
  form { display: flex; flex-direction: column; gap: 6px; }
  textarea {
    width: 100%; border: none; background: transparent; padding: 4px 2px;
    resize: none; min-height: 36px; max-height: 180px; line-height: 1.45; outline: none;
  }
  .composer-bar {
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
  }
  .bar-left, .bar-right {
    display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
  }
  .web-wrap { position: relative; display: inline-flex; align-items: center; }
  .web-menu {
    display: none; position: absolute; bottom: 100%; right: 0; padding-bottom: 6px; z-index: 30;
  }
  .web-wrap:hover .web-menu, .web-wrap:focus-within .web-menu { display: block; }
  .web-menu-card {
    background: var(--bg); border: 1px solid var(--border); border-radius: 12px;
    padding: 5px; min-width: 210px; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18);
    display: flex; flex-direction: column; gap: 2px;
  }
  .web-opt {
    border: none; background: transparent; text-align: left; padding: 7px 10px;
    border-radius: 8px; cursor: pointer; display: flex; flex-direction: column; gap: 2px;
    width: 100%; color: var(--fg);
  }
  .web-opt:hover { background: var(--bg2); }
  .web-opt.selected { background: var(--accent-soft); color: var(--accent); }
  .web-opt-top {
    display: flex; align-items: center; justify-content: space-between;
    font-size: 12.5px; font-weight: 500;
  }
  .web-opt-desc { font-size: 11px; color: var(--muted); }
  .web-opt.selected .web-opt-desc { color: var(--accent); opacity: 0.85; }
  .web-opt-sep { height: 1px; background: var(--border); margin: 3px 4px; }
  .pill-btn {
    height: 30px; line-height: 1; font-size: 12.5px; border-radius: 999px;
    padding: 0 11px; cursor: pointer; white-space: nowrap; flex-shrink: 0;
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    color: var(--muted);
  }
  .pill-btn:hover:not(:disabled) { background: var(--bg3); color: var(--fg); }
  .pill-btn.active {
    background: var(--accent-soft); border-color: var(--accent); color: var(--accent); font-weight: 600;
  }
  .pill-btn.active:hover:not(:disabled) { background: var(--accent-soft); color: var(--accent); }
  .action-btn {
    width: 32px; height: 32px; border-radius: 999px; padding: 0; cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
    background: var(--accent); color: #fff; border: 1px solid transparent;
    transition: background 0.12s ease, transform 0.08s ease;
  }
  .action-btn:hover:not(:disabled) { filter: brightness(1.08); }
  .action-btn:active:not(:disabled) { transform: scale(0.95); }
  .action-btn.stopping { background: var(--fg); color: var(--bg); }
  .action-btn svg { display: block; }
  .state-dot {
    width: 6px; height: 6px; border-radius: 999px; background: currentColor; flex-shrink: 0;
  }
  .hint { font-size: 11.5px; color: var(--muted); white-space: nowrap; }

  @media (max-width: 720px) {
    aside.sidebar { position: fixed; z-index: 20; box-shadow: 4px 0 20px rgba(0, 0, 0, 0.2); }
    .hint { display: none; }
  }

  dialog {
    border: 1px solid var(--border); border-radius: 12px; background: var(--bg); color: var(--fg);
    padding: 18px 20px; width: min(440px, 92vw); box-shadow: 0 12px 32px rgba(0, 0, 0, 0.25);
  }
  dialog::backdrop { background: rgba(0, 0, 0, 0.45); }
  dialog h2 { margin: 0 0 10px; font-size: 16px; }
  dialog h3 { margin: 14px 0 6px; font-size: 13.5px; padding-top: 12px; border-top: 1px solid var(--border); }
  dialog p.note { margin: 0 0 12px; font-size: 12.5px; color: var(--muted); line-height: 1.45; }
  .field { display: flex; flex-direction: column; gap: 4px; margin-bottom: 12px; }
  .field label { font-size: 12.5px; font-weight: 500; }
  .field input, .field select { padding: 7px 10px; font-size: 13px; width: 100%; }
  .dialog-err { color: var(--danger); font-size: 12.5px; margin-bottom: 10px; }
  .dialog-actions { display: flex; justify-content: flex-end; gap: 8px; margin-top: 14px; }
  .dialog-actions button { padding: 7px 14px; font-size: 13px; cursor: pointer; }
  .dialog-actions .primary { background: var(--accent); color: #fff; border-color: transparent; font-weight: 500; }
</style>
</head>
<body>
<aside class="sidebar" id="sidebar">
  <div class="sidebar-top">
    <button type="button" class="new-chat-btn" id="newChatBtn">+ New chat</button>
  </div>
  <div class="history-list" id="historyList"></div>
  <div class="sidebar-bottom">
    <button type="button" class="settings-btn" id="settingsBtn" title="Configure web search provider">
      <span class="settings-left"><span>⚙</span><span>Settings</span></span>
      <span class="settings-sub" id="settingsSub">Web: Off</span>
    </button>
  </div>
</aside>
<div class="workspace">
  <header>
    <button type="button" class="sidebar-toggle" id="sidebarToggle" title="Toggle chat history">☰</button>
    <h1>NVSpool</h1>
    <select id="model" title="Model and strategy"></select>
    <button id="unload" type="button" hidden title="Unload current model to free RAM">Unload</button>
    <span class="stats" id="stats">Local · 127.0.0.1</span>
  </header>
  <main id="chat">
    <div class="empty" id="empty">
      <strong id="emptyTitle">Local MoE chat</strong>
      <span id="emptyBody">Everything runs on this Mac via <code>/v1/chat/completions</code>. Nothing leaves your machine.</span>
    </div>
  </main>
  <footer>
    <div class="composer-card">
      <div class="chips" id="fileChips" hidden></div>
      <form id="form">
        <textarea id="input" rows="1" placeholder="Message NVSpool… (Enter to send, Shift+Enter for newline)"></textarea>
        <div class="composer-bar">
          <div class="bar-left">
            <input type="file" id="fileInput" multiple hidden>
            <button type="button" class="pill-btn" id="attachBtn" title="Attach local file (text, code, CSV, DOCX, PDF — stays offline)">+ Attach</button>
            <span class="hint" id="composerHint">Drop files · stays offline</span>
          </div>
          <div class="bar-right">
            <button type="button" class="pill-btn" id="thinkBtn" aria-pressed="false" title="Toggle model reasoning / thinking"><span class="state-dot" id="thinkDot" hidden></span><span id="thinkLabel">Think: Off</span></button>
            <div class="web-wrap">
              <button type="button" class="pill-btn" id="webBtn" aria-pressed="false" title="Hover for Quick / Deep search"><span class="state-dot" id="webDot" hidden></span><span id="webLabel">Web: Off</span></button>
              <div class="web-menu" id="webMenu">
                <div class="web-menu-card">
                  <button type="button" class="web-opt" id="webQuickOpt">
                    <span class="web-opt-top"><span>Quick search</span><span id="webQuickCheck"></span></span>
                    <span class="web-opt-desc">Fast single-hop web lookup</span>
                  </button>
                  <button type="button" class="web-opt" id="webDeepOpt">
                    <span class="web-opt-top"><span>Deep search</span><span id="webDeepCheck"></span></span>
                    <span class="web-opt-desc">Multi-hop research with gap checks</span>
                  </button>
                  <div class="web-opt-sep" id="webOffSep" hidden></div>
                  <button type="button" class="web-opt" id="webOffOpt" hidden>
                    <span class="web-opt-top"><span>Turn web search off</span></span>
                  </button>
                </div>
              </div>
            </div>
            <button class="action-btn" id="actionBtn" type="submit" title="Send message" aria-label="Send message">
              <svg id="sendIcon" width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <path d="M8 13V3M8 3L3.75 7.25M8 3L12.25 7.25" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
              </svg>
              <svg id="stopIcon" width="12" height="12" viewBox="0 0 12 12" fill="currentColor" hidden aria-hidden="true">
                <rect x="1" y="1" width="10" height="10" rx="2"/>
              </svg>
            </button>
          </div>
        </div>
      </form>
    </div>
  </footer>
</div>
<dialog id="webDialog">
  <h2>Settings</h2>
  <div class="field">
    <label for="contextPreset">Context length (prompt + reply tokens)</label>
    <select id="contextPreset">
      <option value="32768">32,768 (32K)</option>
      <option value="65536">65,536 (64K)</option>
      <option value="131072">131,072 (128K)</option>
      <option value="262144">262,144 (256K)</option>
      <option value="custom">Custom…</option>
    </select>
  </div>
  <div class="field" id="contextCustomField" hidden>
    <label for="contextCustom">Custom context tokens</label>
    <input type="number" id="contextCustom" min="512" step="1024" placeholder="e.g. 98304">
  </div>
  <p class="note">Applies immediately without reloading weights. KV cache grows dynamically with prompt length; larger active contexts use more RAM.</p>
  <h3>Web Search (Opt-in)</h3>
  <p class="note">Web search is off by default. Configure a provider below (saved locally to <code>~/.nvspool/web.toml</code> with <code>0600</code> permissions) or via <code>NVSPOOL_WEB_PROVIDER</code>. Attached local files are never sent to search providers.</p>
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
const STORAGE_KEY = "nvspool.chatHistory.v1";
const MAX_CHATS = 50;

const sidebar = document.getElementById("sidebar");
const sidebarToggle = document.getElementById("sidebarToggle");
const newChatBtn = document.getElementById("newChatBtn");
const historyList = document.getElementById("historyList");
const chat = document.getElementById("chat");
const empty = document.getElementById("empty");
const emptyTitle = document.getElementById("emptyTitle");
const emptyBody = document.getElementById("emptyBody");
const modelSel = document.getElementById("model");
const unloadBtn = document.getElementById("unload");
const statsEl = document.getElementById("stats");
const input = document.getElementById("input");
const actionBtn = document.getElementById("actionBtn");
const sendIcon = document.getElementById("sendIcon");
const stopIcon = document.getElementById("stopIcon");
const form = document.getElementById("form");
const fileInput = document.getElementById("fileInput");
const attachBtn = document.getElementById("attachBtn");
const fileChips = document.getElementById("fileChips");
const thinkBtn = document.getElementById("thinkBtn");
const thinkDot = document.getElementById("thinkDot");
const thinkLabel = document.getElementById("thinkLabel");
const webBtn = document.getElementById("webBtn");
const webDot = document.getElementById("webDot");
const webLabel = document.getElementById("webLabel");
const webQuickOpt = document.getElementById("webQuickOpt");
const webDeepOpt = document.getElementById("webDeepOpt");
const webQuickCheck = document.getElementById("webQuickCheck");
const webDeepCheck = document.getElementById("webDeepCheck");
const webOffSep = document.getElementById("webOffSep");
const webOffOpt = document.getElementById("webOffOpt");
const settingsBtn = document.getElementById("settingsBtn");
const settingsSub = document.getElementById("settingsSub");
const composerHint = document.getElementById("composerHint");
const webDialog = document.getElementById("webDialog");
const contextPresetSel = document.getElementById("contextPreset");
const contextCustomField = document.getElementById("contextCustomField");
const contextCustomInput = document.getElementById("contextCustom");
const webProviderSel = document.getElementById("webProvider");
const apiKeyField = document.getElementById("apiKeyField");
const webApiKeyInput = document.getElementById("webApiKey");
const searxField = document.getElementById("searxField");
const webSearxUrlInput = document.getElementById("webSearxUrl");
const webDialogErr = document.getElementById("webDialogErr");

let chatHistory = [];
let activeChatId = null;
let messages = [];      // LLM payload messages ({role, content})
let entries = [];       // Rich UI timeline entries (user/assistant/notice)
let attachedFiles = [];
const activeStreams = new Map(); // chatId -> { chatId, ctrl, statusText, replyText, reasoningText, sources, stats, ui }
let switching = false;
let loadedModelName = null;
let activeContext = null;
let canSwitch = false;
let autoScroll = true;
let thinkEnabled = false;
let webEnabled = false;
let webMode = "quick";
let pendingWebMode = null;
let webCfg = { configured: false, provider: "", has_api_key: false, searxng_url: "", source: "none" };

if (window.innerWidth < 760) sidebar.classList.add("collapsed");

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

function fmtTime(ts) {
  if (!ts) return "";
  const diff = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diff < 60) return "just now";
  if (diff < 3600) return Math.floor(diff / 60) + "m ago";
  if (diff < 86400) return Math.floor(diff / 3600) + "h ago";
  return new Date(ts).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function isSafeHttpUrl(raw) {
  try {
    const u = new URL(raw);
    return u.protocol === "http:" || u.protocol === "https:";
  } catch {
    return false;
  }
}

function autoResizeInput() {
  input.style.height = "auto";
  input.style.height = Math.min(180, Math.max(36, input.scrollHeight)) + "px";
}
input.addEventListener("input", autoResizeInput);

/* --- Local chat history persistence (localStorage, 100% on-device) --- */
function loadHistoryFromStorage() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) chatHistory = parsed.filter(c => c && c.id && Array.isArray(c.messages));
  } catch {}
}

function persistHistory() {
  chatHistory.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
  if (chatHistory.length > MAX_CHATS) chatHistory = chatHistory.slice(0, MAX_CHATS);
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(chatHistory));
      return;
    } catch {
      if (attempt === 0) {
        // Trim bulky inlined <file> text from non-active older chats first
        for (const c of chatHistory) {
          if (c.id === activeChatId) continue;
          c.messages = c.messages.map(m => ({
            ...m,
            content: typeof m.content === "string"
              ? m.content.replace(/<file\\b[^>]*>[\\s\\S]*?<\\/file>/g, "[attached file omitted from archive]")
              : m.content,
          }));
        }
      } else if (chatHistory.length > 1) {
        chatHistory.pop();
      } else {
        return;
      }
    }
  }
}

function makeChatTitle(text) {
  const clean = (text || "").replace(/\\s+/g, " ").trim();
  return clean.length > 44 ? (clean.slice(0, 44) + "…") : (clean || "New chat");
}

function saveActiveChat(titleHint = null) {
  if (!messages.length && !entries.length) return;
  const now = Date.now();
  let rec = chatHistory.find(c => c.id === activeChatId);
  if (!rec) {
    activeChatId = "chat-" + now + "-" + Math.random().toString(36).slice(2, 7);
    rec = {
      id: activeChatId,
      title: makeChatTitle(titleHint || "New chat"),
      createdAt: now,
      updatedAt: now,
      model: modelSel.value || loadedModelName || "",
      messages: [],
      entries: [],
    };
    chatHistory.unshift(rec);
  }
  rec.updatedAt = now;
  if (modelSel.value) rec.model = modelSel.value;
  rec.messages = messages.slice();
  rec.entries = entries.slice();
  persistHistory();
  renderHistoryList();
}

function renderHistoryList() {
  historyList.innerHTML = "";
  if (!chatHistory.length) {
    const div = document.createElement("div");
    div.className = "history-empty";
    div.textContent = "No saved chats yet. Your conversations stay locally in this browser.";
    historyList.appendChild(div);
    return;
  }
  for (const item of chatHistory) {
    const row = document.createElement("div");
    row.className = "history-item" + (item.id === activeChatId ? " active" : "");
    const meta = document.createElement("div");
    meta.className = "history-meta";
    const titleRow = document.createElement("div");
    titleRow.className = "history-title-row";
    const isLive = activeStreams.has(item.id);
    if (isLive) {
      const dot = document.createElement("span");
      dot.className = "history-live-dot";
      dot.title = "Streaming in background";
      titleRow.appendChild(dot);
    }
    const title = document.createElement("div");
    title.className = "history-title";
    title.textContent = item.title || "Untitled chat";
    titleRow.appendChild(title);
    const sub = document.createElement("div");
    sub.className = "history-sub";
    const mPart = item.model ? baseName(item.model) : "";
    const tPart = isLive ? "streaming…" : fmtTime(item.updatedAt);
    sub.textContent = [mPart, tPart].filter(Boolean).join(" · ");
    meta.appendChild(titleRow);
    meta.appendChild(sub);

    const del = document.createElement("button");
    del.type = "button";
    del.className = "history-del";
    del.title = "Delete chat";
    del.textContent = "×";
    del.onclick = (e) => {
      e.stopPropagation();
      const live = activeStreams.get(item.id);
      if (live) {
        live.ui = null;
        live.ctrl.abort();
        activeStreams.delete(item.id);
      }
      chatHistory = chatHistory.filter(c => c.id !== item.id);
      persistHistory();
      if (item.id === activeChatId) {
        resetConversation();
        updateControls();
      } else {
        updateControls();
      }
      renderHistoryList();
    };

    row.onclick = () => {
      if (item.id === activeChatId) return;
      openChatById(item.id);
      if (window.innerWidth < 720) sidebar.classList.add("collapsed");
    };
    row.appendChild(meta);
    row.appendChild(del);
    historyList.appendChild(row);
  }
}

function formatTurnStats(st) {
  if (!st || typeof st !== "object") return "";
  const parts = [];
  if (typeof st.prefill_tok_s === "number" && st.prefill_tok_s > 0) {
    parts.push("Prefill: " + st.prefill_tok_s.toFixed(1) + " tok/s");
  } else if (st.prefilled_tokens === 0 && typeof st.reused_tokens === "number" && st.reused_tokens > 0) {
    parts.push("Prefill: cached");
  }
  if (typeof st.decode_tok_s === "number" && st.decode_tok_s > 0) {
    parts.push("Decode: " + st.decode_tok_s.toFixed(1) + " tok/s");
  }
  if (typeof st.completion_tokens === "number" && st.completion_tokens > 0) {
    parts.push(st.completion_tokens + " tok");
  }
  if (st.model) parts.push(st.model);
  return parts.join(" · ");
}

function renderTurnStatsInto(el, st) {
  const txt = formatTurnStats(st);
  if (!txt) {
    el.hidden = true;
    return;
  }
  el.textContent = txt;
  el.hidden = false;
}

function renderSourcesInto(container, sources) {
  container.innerHTML = "";
  if (!Array.isArray(sources) || !sources.length) {
    container.hidden = true;
    return;
  }
  for (const src of sources) {
    if (!src.url || !isSafeHttpUrl(src.url)) continue;
    const a = document.createElement("a");
    a.className = "source-pill";
    a.href = src.url;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    a.title = src.title || src.url;
    const span = document.createElement("span");
    span.textContent = "[" + src.num + "] " + (src.domain || src.title || src.url);
    a.appendChild(span);
    container.appendChild(a);
  }
  container.hidden = container.children.length === 0;
}

function detachVisibleStream() {
  for (const st of activeStreams.values()) st.ui = null;
}

function openChatById(id) {
  const rec = chatHistory.find(c => c.id === id);
  if (!rec) return;
  detachVisibleStream();
  activeChatId = rec.id;
  messages = (rec.messages || []).slice();
  entries = (rec.entries || []).slice();
  attachedFiles = [];
  renderFileChips();
  chat.innerHTML = "";
  chat.appendChild(empty);
  const live = activeStreams.get(rec.id) || null;
  empty.hidden = entries.length > 0 || Boolean(live);
  for (const ent of entries) {
    if (ent.kind === "notice") {
      appendBubble("notice", ent.text, false);
    } else if (ent.kind === "user") {
      appendBubble("user", ent.displayText || "", false, ent.files || null);
    } else if (ent.kind === "assistant") {
      const ui = createAssistantBubble(false);
      ui.statusEl.hidden = true;
      if (ent.reasoning) {
        ui.thinkDetails.hidden = false;
        ui.thinkDetails.open = false;
        ui.thinkSummary.textContent = "Thought";
        ui.thinkBody.textContent = ent.reasoning;
      }
      ui.bodyEl.textContent = ent.content || "";
      renderSourcesInto(ui.sourcesEl, ent.sources || []);
      renderTurnStatsInto(ui.statsEl, ent.stats || null);
    }
  }
  if (live) {
    const ui = createAssistantBubble(false);
    if (live.statusText && !live.replyText && !live.reasoningText) {
      ui.statusEl.hidden = false;
      ui.statusEl.textContent = live.statusText;
    } else {
      ui.statusEl.hidden = true;
    }
    if (live.reasoningText) {
      ui.thinkDetails.hidden = false;
      ui.thinkSummary.textContent = live.replyText ? "Thought" : "Thinking…";
      ui.thinkBody.textContent = live.reasoningText;
    }
    ui.bodyEl.textContent = live.replyText || "";
    renderSourcesInto(ui.sourcesEl, live.sources || []);
    renderTurnStatsInto(ui.statsEl, live.stats || null);
    live.ui = ui;
  }
  autoScroll = true;
  scrollToBottom(true);
  renderHistoryList();
  updateControls();
}

function resetConversation() {
  // Keep any running chats streaming in the background; just open a fresh compose view.
  detachVisibleStream();
  activeChatId = null;
  messages = [];
  entries = [];
  attachedFiles = [];
  renderFileChips();
  chat.innerHTML = "";
  chat.appendChild(empty);
  empty.hidden = false;
  renderHistoryList();
}

function renderFileChips() {
  fileChips.innerHTML = "";
  fileChips.hidden = attachedFiles.length === 0;
  attachedFiles.forEach((f, idx) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.title = f.name + " · " + fmtTokens(f.approx_tokens) + (f.truncated ? " (capped)" : "");
    const lbl = document.createElement("span");
    lbl.className = "chip-name";
    lbl.textContent = f.name + " · " + fmtTokens(f.approx_tokens);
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
  const streaming = Boolean(activeChatId && activeStreams.has(activeChatId));
  const anyStreaming = activeStreams.size > 0;
  const busy = switching || streaming;
  const ready = Boolean(modelSel.value) && !busy;
  modelSel.disabled = switching || anyStreaming;
  unloadBtn.disabled = switching || anyStreaming;
  unloadBtn.hidden = !(canSwitch && loadedModelName);
  attachBtn.disabled = busy;

  // Single morphing Send (up-arrow) <-> Stop (filled square) button
  actionBtn.type = streaming ? "button" : "submit";
  actionBtn.disabled = !streaming && !ready;
  actionBtn.classList.toggle("stopping", streaming);
  actionBtn.title = streaming ? "Stop generation" : "Send message";
  actionBtn.setAttribute("aria-label", streaming ? "Stop generation" : "Send message");
  sendIcon.hidden = streaming;
  stopIcon.hidden = !streaming;

  // Explicit On/Off state cues for Think & Web (colored dot + highlight ONLY when On)
  thinkBtn.classList.toggle("active", thinkEnabled);
  thinkBtn.setAttribute("aria-pressed", String(thinkEnabled));
  thinkDot.hidden = !thinkEnabled;
  thinkLabel.textContent = thinkEnabled ? "Think: On" : "Think: Off";

  if (!webCfg.configured) webEnabled = false;
  webBtn.classList.toggle("active", webEnabled);
  webBtn.setAttribute("aria-pressed", String(webEnabled));
  webDot.hidden = !webEnabled;
  webLabel.textContent = webEnabled
    ? (webMode === "deep" ? "Web: Deep" : "Web: Quick")
    : "Web: Off";
  webBtn.title = webCfg.configured
    ? ("Web search (" + webCfg.provider + ") — hover for Quick / Deep")
    : "Web search not configured — hover to choose Quick / Deep or open Settings";
  webQuickOpt.classList.toggle("selected", webEnabled && webMode === "quick");
  webDeepOpt.classList.toggle("selected", webEnabled && webMode === "deep");
  webQuickCheck.textContent = (webEnabled && webMode === "quick") ? "✓" : "";
  webDeepCheck.textContent = (webEnabled && webMode === "deep") ? "✓" : "";
  webOffSep.hidden = !webEnabled;
  webOffOpt.hidden = !webEnabled;
  settingsSub.textContent = webCfg.configured ? ("Web: " + webCfg.provider) : "Web: Off";
  composerHint.textContent = webEnabled
    ? ("Web: " + (webMode === "deep" ? "Deep" : "Quick") + " (" + webCfg.provider + ") · local files stay on Mac")
    : "Drop files · stays offline";
  if (switching) {
    emptyTitle.textContent = "Loading model…";
    emptyBody.textContent = "Streaming core weights into unified memory.";
  } else if (!loadedModelName) {
    emptyTitle.textContent = "Select a model to load";
    emptyBody.textContent = modelSel.options.length > 1
      ? "Pick any installed model in the top menu. Only one model is held in RAM at a time."
      : "No ready models found yet. Run nvspool pull <model> or pass --models-dir.";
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
      activeContext = (typeof s.context === "number" && s.context > 0) ? s.context : activeContext;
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
      if (typeof s.context === "number" && s.context > 0 && s.model) {
        parts.push((s.context >= 1024 ? Math.round(s.context / 1024) + "K" : s.context) + " ctx");
      }
      const dec = (s.active_batch > 1 && typeof s.batch_agg_tok_s === "number" && s.batch_agg_tok_s > 0)
        ? s.batch_agg_tok_s
        : ((s.last_request && typeof s.last_request.decode_tok_s === "number") ? s.last_request.decode_tok_s : s.decode_tok_s);
      if (typeof dec === "number" && dec > 0 && s.model) {
        parts.push(dec.toFixed(1) + (s.active_batch > 1 ? " agg tok/s" : " tok/s"));
      }
      if (typeof s.active_batch === "number" && s.active_batch > 1) {
        parts.push("batch " + s.active_batch + "/" + (s.max_batch || s.active_batch));
      } else if (s.busy && !s.loading) {
        parts.push("busy");
      }
      if (typeof s.queued === "number" && s.queued > 0) {
        parts.push(s.queued + " queued");
      }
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
      tag.title = f.name;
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

function createAssistantBubble(forceScroll = true) {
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
  const statsEl = document.createElement("div");
  statsEl.className = "msg-stats";
  statsEl.hidden = true;
  el.appendChild(statusEl);
  el.appendChild(thinkDetails);
  el.appendChild(bodyEl);
  el.appendChild(sourcesEl);
  el.appendChild(statsEl);
  chat.appendChild(el);
  if (forceScroll) scrollToBottom(true);

  const ui = {
    el, statusEl, thinkDetails, thinkSummary, thinkBody, bodyEl, sourcesEl, statsEl,
    thinkAutoScroll: true,
  };
  thinkBody.addEventListener("scroll", () => {
    ui.thinkAutoScroll = (thinkBody.scrollHeight - thinkBody.scrollTop - thinkBody.clientHeight) < 32;
  });
  thinkDetails.addEventListener("toggle", () => {
    if (thinkDetails.open && ui.thinkAutoScroll) {
      thinkBody.scrollTop = thinkBody.scrollHeight;
    }
  });
  return ui;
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

sidebarToggle.onclick = () => sidebar.classList.toggle("collapsed");
newChatBtn.onclick = () => {
  resetConversation();
  updateControls();
  input.focus();
};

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

function syncContextFields() {
  contextCustomField.hidden = contextPresetSel.value !== "custom";
}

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
  const ctxVal = activeContext || 65536;
  const presets = ["32768", "65536", "131072", "262144"];
  if (presets.includes(String(ctxVal))) {
    contextPresetSel.value = String(ctxVal);
    contextCustomInput.value = "";
  } else {
    contextPresetSel.value = "custom";
    contextCustomInput.value = String(ctxVal);
  }
  syncContextFields();
  webProviderSel.value = webCfg.provider || "";
  webApiKeyInput.value = "";
  webSearxUrlInput.value = webCfg.searxng_url || "";
  syncWebDialogFields();
  webDialog.showModal();
}

contextPresetSel.addEventListener("change", syncContextFields);
webProviderSel.addEventListener("change", syncWebDialogFields);
document.getElementById("webCancel").onclick = () => { pendingWebMode = null; webDialog.close(); };
settingsBtn.onclick = () => { pendingWebMode = null; openWebDialog(); };

function selectWebMode(mode) {
  if (!webCfg.configured) {
    pendingWebMode = mode;
    openWebDialog();
    return;
  }
  webMode = mode;
  webEnabled = true;
  updateControls();
  webBtn.blur();
}

webQuickOpt.onclick = () => selectWebMode("quick");
webDeepOpt.onclick = () => selectWebMode("deep");
webOffOpt.onclick = () => {
  webEnabled = false;
  updateControls();
  webBtn.blur();
};

webBtn.onclick = () => {
  if (!webCfg.configured) {
    pendingWebMode = webMode || "quick";
    openWebDialog();
    return;
  }
  webEnabled = !webEnabled;
  updateControls();
};

document.getElementById("webSave").onclick = async () => {
  webDialogErr.hidden = true;
  try {
    const rawCtx = contextPresetSel.value === "custom" ? contextCustomInput.value : contextPresetSel.value;
    const nextCtx = parseInt(String(rawCtx || "").trim(), 10);
    if (!Number.isInteger(nextCtx) || nextCtx <= 0) {
      throw new Error("Context length must be a positive integer.");
    }
    if (nextCtx !== activeContext) {
      const cRes = await fetch("/v1/models/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ context: nextCtx }),
      });
      const cData = await cRes.json();
      if (!cRes.ok) throw new Error((cData.error && cData.error.message) || ("HTTP " + cRes.status));
      activeContext = cData.context || nextCtx;
    }

    const webChanged = (
      webProviderSel.value !== (webCfg.provider || "") ||
      Boolean(webApiKeyInput.value.trim()) ||
      (webProviderSel.value === "searxng" && webSearxUrlInput.value.trim() !== (webCfg.searxng_url || "")) ||
      Boolean(pendingWebMode)
    );
    if (webChanged) {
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
      if (webCfg.configured) {
        if (pendingWebMode) webMode = pendingWebMode;
        webEnabled = true;
      } else {
        webEnabled = false;
      }
    }
    pendingWebMode = null;
    updateControls();
    await refreshMeta();
    webDialog.close();
  } catch (err) {
    webDialogErr.textContent = String(err.message || err);
    webDialogErr.hidden = false;
  }
};

modelSel.addEventListener("change", async () => {
  const chosen = modelSel.value;
  if (!chosen || switching || activeStreams.size > 0) return;
  const nextBase = baseName(chosen);
  const changingModel = nextBase !== loadedModelName;
  switching = true;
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
    if (changingModel && messages.length) {
      const note = "Switched model to " + chosen + " (chat context retained)";
      entries.push({ kind: "notice", text: note });
      appendBubble("notice", note, true);
      saveActiveChat();
    }
  } catch (err) {
    appendBubble("error", "Could not load " + chosen + ": " + (err.message || err), true);
  } finally {
    switching = false;
    await refreshMeta();
  }
});

unloadBtn.addEventListener("click", async () => {
  if (switching || activeStreams.size > 0 || !loadedModelName) return;
  switching = true;
  statsEl.textContent = "Unloading " + loadedModelName + "…";
  updateControls();
  try {
    await fetch("/v1/models/unload", { method: "POST" });
    loadedModelName = null;
    if (messages.length) {
      const note = "Model unloaded (chat context retained)";
      entries.push({ kind: "notice", text: note });
      appendBubble("notice", note, true);
      saveActiveChat();
    }
  } catch (err) {
    appendBubble("error", "Unload failed: " + (err.message || err), true);
  } finally {
    switching = false;
    await refreshMeta();
  }
});

actionBtn.addEventListener("click", () => {
  const live = activeChatId ? activeStreams.get(activeChatId) : null;
  if (live) live.ctrl.abort();
});

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault();
    const curStreaming = Boolean(activeChatId && activeStreams.has(activeChatId));
    if (!curStreaming) form.requestSubmit();
  }
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = input.value.trim();
  const curStreaming = Boolean(activeChatId && activeStreams.has(activeChatId));
  if ((!text && !attachedFiles.length) || curStreaming || switching || !modelSel.value) return;
  const filesForTurn = attachedFiles.slice();
  const fileMeta = filesForTurn.map(f => ({ name: f.name, approx_tokens: f.approx_tokens }));
  attachedFiles = [];
  renderFileChips();
  input.value = "";
  autoResizeInput();
  autoScroll = true;

  let promptContent = text;
  if (filesForTurn.length) {
    const blocks = filesForTurn.map(f => '<file name="' + f.name + '">\\n' + f.text + '\\n</file>');
    promptContent = blocks.join("\\n\\n") + (text ? ("\\n\\n" + text) : "\\n\\nSummarize and inspect the attached file(s).");
  }
  const displayUserText = text || ("Inspect " + filesForTurn.map(f => f.name).join(", "));
  messages.push({ role: "user", content: promptContent });
  entries.push({ kind: "user", displayText: displayUserText, files: fileMeta });
  appendBubble("user", displayUserText, true, fileMeta);
  saveActiveChat(displayUserText);

  const targetChatId = activeChatId;
  const payloadMessages = messages.slice();
  const ui = createAssistantBubble(true);
  const ctrl = new AbortController();
  const st = {
    chatId: targetChatId,
    ctrl,
    statusText: "",
    replyText: "",
    reasoningText: "",
    sources: [],
    stats: null,
    ui,
  };
  activeStreams.set(targetChatId, st);
  renderHistoryList();
  updateControls();

  const isVisible = () => activeChatId === targetChatId && Boolean(st.ui);
  const commitAssistantTurn = () => {
    const asstMsg = { role: "assistant", content: st.replyText };
    const asstEnt = {
      kind: "assistant",
      content: st.replyText,
      reasoning: st.reasoningText,
      sources: st.sources,
      stats: st.stats,
    };
    const rec = chatHistory.find(c => c.id === targetChatId);
    if (rec) {
      rec.messages = (rec.messages || []).concat([asstMsg]);
      rec.entries = (rec.entries || []).concat([asstEnt]);
      rec.updatedAt = Date.now();
      persistHistory();
    }
    if (activeChatId === targetChatId) {
      messages.push(asstMsg);
      entries.push(asstEnt);
    }
  };

  try {
    const payload = {
      model: modelSel.value || undefined,
      messages: payloadMessages,
      stream: true,
      thinking: thinkEnabled,
    };
    if (webEnabled) {
      payload.web = true;
      payload.web_mode = webMode || "quick";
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
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split("\\n");
      buf = lines.pop() || "";
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const raw = line.slice(6).trim();
        if (raw === "[DONE]") continue;
        const obj = JSON.parse(raw);
        if (obj.error) throw new Error(obj.error.message || "server error");
        if (obj.nvspool_status) {
          st.statusText = obj.nvspool_status.detail || obj.nvspool_status.stage || "";
          if (isVisible()) {
            st.ui.statusEl.hidden = false;
            st.ui.statusEl.textContent = st.statusText;
            scrollToBottom();
          }
        }
        if (Array.isArray(obj.nvspool_sources) && obj.nvspool_sources.length) {
          st.sources = obj.nvspool_sources;
          if (isVisible()) {
            renderSourcesInto(st.ui.sourcesEl, st.sources);
            scrollToBottom();
          }
        }
        if (obj.nvspool_stats) {
          st.stats = obj.nvspool_stats;
          if (isVisible()) {
            renderTurnStatsInto(st.ui.statsEl, st.stats);
            scrollToBottom();
          }
        }
        const d = obj.choices?.[0]?.delta;
        if (d && d.reasoning_content) {
          const hadAny = Boolean(st.reasoningText || st.replyText);
          st.reasoningText += d.reasoning_content;
          if (isVisible()) {
            if (!hadAny) st.ui.statusEl.hidden = true;
            st.ui.thinkDetails.hidden = false;
            st.ui.thinkBody.textContent = st.reasoningText;
            if (st.ui.thinkDetails.open && st.ui.thinkAutoScroll) {
              st.ui.thinkBody.scrollTop = st.ui.thinkBody.scrollHeight;
            }
            if (!st.replyText) st.ui.bodyEl.textContent = "";
            scrollToBottom();
          }
        }
        if (d && d.content) {
          const firstReply = !st.replyText;
          st.replyText += d.content;
          if (isVisible()) {
            if (firstReply && st.reasoningText) st.ui.thinkSummary.textContent = "Thought";
            if (firstReply) st.ui.statusEl.hidden = true;
            st.ui.bodyEl.textContent = st.replyText;
            scrollToBottom();
          }
        }
      }
    }
    if (isVisible()) {
      if (st.reasoningText) st.ui.thinkSummary.textContent = "Thought";
      st.ui.statusEl.hidden = true;
      if (!st.replyText && !st.reasoningText) st.ui.bodyEl.textContent = "";
    }
    commitAssistantTurn();
  } catch (err) {
    if (err.name !== "AbortError") {
      if (isVisible()) {
        st.ui.el.className = "msg error";
        st.ui.el.textContent = String(err.message || err);
      }
    } else if (st.replyText || st.reasoningText) {
      if (isVisible() && st.reasoningText) st.ui.thinkSummary.textContent = "Thought";
      commitAssistantTurn();
    } else if (isVisible()) {
      st.ui.statusEl.hidden = true;
    }
  } finally {
    if (activeStreams.get(targetChatId) === st) activeStreams.delete(targetChatId);
    renderHistoryList();
    updateControls();
    refreshMeta();
  }
});

loadHistoryFromStorage();
renderHistoryList();
refreshMeta();
refreshWebConfig();
setInterval(() => { refreshMeta(); }, 1500);
</script>
</body>
</html>
"""
