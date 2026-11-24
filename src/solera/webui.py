"""Minimal, 100%-offline baseline web chat UI served at `GET /` by `solera serve` / `solera app`.

Zero external scripts, fonts, or CDN calls: everything stays on 127.0.0.1.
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
    --bg: #ffffff; --bg2: #f5f5f7; --fg: #1d1d1f; --muted: #6e6e73;
    --border: #d2d2d7; --accent: #0071e3; --user: #e8f1fc;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #161618; --bg2: #222226; --fg: #f5f5f7; --muted: #98989d;
      --border: #3a3a3f; --accent: #0a84ff; --user: #1b3252;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif;
    background: var(--bg); color: var(--fg); display: flex; flex-direction: column; height: 100vh;
  }
  header {
    display: flex; align-items: center; gap: 12px; padding: 10px 16px;
    border-bottom: 1px solid var(--border); background: var(--bg2);
  }
  header h1 { font-size: 15px; margin: 0; font-weight: 600; }
  select, button, textarea {
    font: inherit; color: var(--fg); background: var(--bg);
    border: 1px solid var(--border); border-radius: 8px;
  }
  select, header button { padding: 5px 10px; font-size: 13px; cursor: pointer; }
  .stats { margin-left: auto; font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
  main {
    flex: 1; overflow-y: auto; padding: 20px 16px; max-width: 820px; width: 100%; margin: 0 auto;
    display: flex; flex-direction: column; gap: 14px;
  }
  .empty { margin: auto; text-align: center; color: var(--muted); max-width: 440px; line-height: 1.5; }
  .empty strong { color: var(--fg); display: block; font-size: 18px; margin-bottom: 6px; }
  .msg { padding: 10px 14px; border-radius: 12px; white-space: pre-wrap; line-height: 1.5; word-wrap: break-word; }
  .msg.user { align-self: flex-end; background: var(--user); max-width: 82%; }
  .msg.assistant { align-self: flex-start; background: var(--bg2); max-width: 92%; }
  .msg.error { color: #ff6b6b; background: var(--bg2); }
  footer {
    border-top: 1px solid var(--border); padding: 12px 16px; background: var(--bg2);
  }
  form {
    max-width: 820px; margin: 0 auto; display: flex; gap: 8px; align-items: flex-end;
  }
  textarea {
    flex: 1; padding: 10px 12px; resize: none; min-height: 44px; max-height: 180px; line-height: 1.4;
  }
  .send {
    background: var(--accent); color: #fff; border-color: transparent;
    padding: 10px 16px; font-weight: 500; cursor: pointer;
  }
  .send:disabled { opacity: 0.5; cursor: default; }
  .stop { padding: 10px 14px; cursor: pointer; }
</style>
</head>
<body>
<header>
  <h1>Solera</h1>
  <select id="model" title="Model and strategy"></select>
  <button id="clear" type="button">New chat</button>
  <span class="stats" id="stats">Local · 127.0.0.1</span>
</header>
<main id="chat">
  <div class="empty" id="empty">
    <strong>Local MoE chat</strong>
    Everything runs on this Mac via <code>/v1/chat/completions</code>. Nothing leaves your machine.
  </div>
</main>
<footer>
  <form id="form">
    <textarea id="input" rows="1" placeholder="Message Solera… (Enter to send, Shift+Enter for newline)"></textarea>
    <button class="stop" id="stop" type="button" hidden>Stop</button>
    <button class="send" id="send" type="submit">Send</button>
  </form>
</footer>
<script>
const chat = document.getElementById("chat");
const empty = document.getElementById("empty");
const modelSel = document.getElementById("model");
const statsEl = document.getElementById("stats");
const input = document.getElementById("input");
const sendBtn = document.getElementById("send");
const stopBtn = document.getElementById("stop");
const form = document.getElementById("form");
let messages = [];
let controller = null;
let chatEpoch = 0;

async function refreshMeta() {
  try {
    const [mRes, sRes] = await Promise.all([fetch("/v1/models"), fetch("/stats")]);
    const s = sRes.ok ? await sRes.json() : null;
    if (mRes.ok) {
      const m = await mRes.json();
      const cur = modelSel.value;
      modelSel.innerHTML = "";
      for (const item of (m.data || [])) {
        const opt = document.createElement("option");
        opt.value = item.id; opt.textContent = item.id;
        modelSel.appendChild(opt);
      }
      const want = cur || (s && s.model);
      if (want && [...modelSel.options].some(o => o.value === want)) modelSel.value = want;
    }
    if (s) {
      const parts = [];
      if (typeof s.phys_footprint_gb === "number") parts.push(s.phys_footprint_gb.toFixed(1) + " GB RAM");
      const dec = (s.last_request && typeof s.last_request.decode_tok_s === "number") ? s.last_request.decode_tok_s : s.decode_tok_s;
      if (typeof dec === "number" && dec > 0) parts.push(dec.toFixed(1) + " tok/s");
      if (s.busy) parts.push("busy");
      statsEl.textContent = parts.length ? parts.join(" · ") : "Ready · 127.0.0.1";
    }
  } catch {}
}

function appendBubble(role, text) {
  if (empty) empty.hidden = true;
  const el = document.createElement("div");
  el.className = "msg " + role;
  el.textContent = text;
  chat.appendChild(el);
  chat.scrollTop = chat.scrollHeight;
  return el;
}

document.getElementById("clear").onclick = () => {
  chatEpoch += 1;
  if (controller) controller.abort();
  controller = null;
  sendBtn.disabled = false;
  stopBtn.hidden = true;
  messages = [];
  chat.innerHTML = "";
  chat.appendChild(empty);
  empty.hidden = false;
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
  if (!text || controller) return;
  input.value = "";
  const epoch = chatEpoch;
  messages.push({ role: "user", content: text });
  appendBubble("user", text);
  const replyEl = appendBubble("assistant", "…");
  let replyText = "";
  const ctrl = new AbortController();
  controller = ctrl;
  sendBtn.disabled = true;
  stopBtn.hidden = false;
  try {
    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: modelSel.value || undefined, messages, stream: true }),
      signal: ctrl.signal,
    });
    if (!res.ok) throw new Error("HTTP " + res.status + ": " + await res.text());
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
        const payload = line.slice(6).trim();
        if (payload === "[DONE]") continue;
        const obj = JSON.parse(payload);
        if (obj.error) throw new Error(obj.error.message || "server error");
        const delta = obj.choices?.[0]?.delta?.content;
        if (delta && epoch === chatEpoch) {
          replyText += delta;
          replyEl.textContent = replyText;
          chat.scrollTop = chat.scrollHeight;
        }
      }
    }
    if (epoch === chatEpoch) {
      messages.push({ role: "assistant", content: replyText });
    }
  } catch (err) {
    if (epoch !== chatEpoch) return;
    if (err.name !== "AbortError") {
      replyEl.className = "msg error";
      replyEl.textContent = String(err.message || err);
    } else if (replyText) {
      messages.push({ role: "assistant", content: replyText });
    }
  } finally {
    if (epoch === chatEpoch) {
      controller = null;
      sendBtn.disabled = false;
      stopBtn.hidden = true;
      refreshMeta();
    }
  }
});

refreshMeta();
setInterval(refreshMeta, 5000);
</script>
</body>
</html>
"""
