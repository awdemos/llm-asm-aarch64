#!/usr/bin/env python3
"""Web chat UI for build/asm-llm-aarch64 (pure-assembly Qwen3-0.6B engine).

Serves a single-page chat interface on 0.0.0.0:8000. Each browser session
gets its own persistent `--chat` process (real multi-turn KV-cache).
Stdlib only, zero dependencies.

Usage: python3 scripts/web_chat.py [--port 8000] [--threads 16] [--max-tokens 256]
"""

import argparse
import json
import os
import queue
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BINARY = os.path.join(ROOT, "build", "asm-llm-aarch64")
MODEL = os.path.join(ROOT, "models", "qwen3-0.6b-q8_0.asmbin")

DECODE_RE = re.compile(r"decode\s*:\s*(\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s")


class ChatSession:
    """One persistent asm-llm --chat process."""

    def __init__(self, threads, max_tokens):
        self.lock = threading.Lock()
        self.last_used = time.time()
        self.proc = subprocess.Popen(
            [BINARY, "-m", MODEL, "--chat", "-n", str(max_tokens),
             "-t", str(threads)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=0)
        self.stdout_q = queue.Queue()
        self.stderr_q = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc.stdout,
                         self.stdout_q), daemon=True).start()
        threading.Thread(target=self._pump, args=(self.proc.stderr,
                         self.stderr_q), daemon=True).start()

    @staticmethod
    def _pump(stream, q):
        try:
            for line in stream:
                q.put(line)
        except ValueError:
            pass

    def turn(self, message, timeout=300):
        """Send one user line, return (reply, stats) once decode finishes."""
        with self.lock:
            self.last_used = time.time()
            if self.proc.poll() is not None:
                raise RuntimeError("chat process exited")
            # drain stale output
            for q in (self.stdout_q, self.stderr_q):
                try:
                    while True:
                        q.get_nowait()
                except queue.Empty:
                    pass
            self.proc.stdin.write(message.replace("\n", " ") + "\n")
            self.proc.stdin.flush()
            # wait for the decode stats line on stderr (printed after reply)
            stats = ""
            deadline = time.time() + timeout
            while time.time() < deadline:
                try:
                    line = self.stderr_q.get(timeout=deadline - time.time())
                except queue.Empty:
                    break
                m = DECODE_RE.search(line)
                if m:
                    stats = f"{m.group(1)} tok | {m.group(3)} tok/s"
                    break
            # collect reply text from stdout (brief grace for trailing bytes)
            parts = []
            grace = time.time() + 0.5
            while time.time() < grace:
                try:
                    parts.append(self.stdout_q.get(
                        timeout=max(0.0, grace - time.time())))
                except queue.Empty:
                    break
            reply = "".join(parts).strip()
            self.last_used = time.time()
            return reply, stats

    def command(self, cmd):
        with self.lock:
            self.proc.stdin.write(cmd + "\n")
            self.proc.stdin.flush()
            time.sleep(0.3)
            for q in (self.stdout_q, self.stderr_q):
                try:
                    while True:
                        q.get_nowait()
                except queue.Empty:
                    pass

    def close(self):
        try:
            self.proc.stdin.write("/quit\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


class SessionManager:
    def __init__(self, threads, max_tokens, idle_ttl=900):
        self.threads = threads
        self.max_tokens = max_tokens
        self.idle_ttl = idle_ttl
        self.sessions = {}
        self.lock = threading.Lock()
        threading.Thread(target=self._reaper, daemon=True).start()

    def get(self, sid):
        with self.lock:
            s = self.sessions.get(sid)
            if s is None or s.proc.poll() is not None:
                s = ChatSession(self.threads, self.max_tokens)
                self.sessions[sid] = s
            return s

    def drop(self, sid):
        with self.lock:
            s = self.sessions.pop(sid, None)
        if s:
            s.close()

    def _reaper(self):
        while True:
            time.sleep(60)
            now = time.time()
            with self.lock:
                stale = [k for k, s in self.sessions.items()
                         if now - s.last_used > self.idle_ttl]
                victims = [self.sessions.pop(k) for k in stale]
            for s in victims:
                s.close()


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>asm-llm-aarch64 chat</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-monospace, Menlo, Consolas, monospace;
         background: #0d1117; color: #e6edf3; height: 100vh;
         display: flex; flex-direction: column; }
  header { padding: 10px 16px; background: #161b22; border-bottom: 1px solid #30363d;
           display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  header h1 { font-size: 15px; margin: 0; color: #58a6ff; }
  header .sub { font-size: 12px; color: #8b949e; }
  header button, header label { font-size: 12px; }
  #log { flex: 1; overflow-y: auto; padding: 16px; }
  .msg { max-width: 820px; margin: 0 auto 12px; padding: 10px 14px;
         border-radius: 10px; white-space: pre-wrap; word-wrap: break-word;
         line-height: 1.45; font-size: 14px; }
  .user { background: #1f6feb33; border: 1px solid #1f6feb66; }
  .bot  { background: #161b22; border: 1px solid #30363d; }
  .meta { font-size: 11px; color: #8b949e; margin-top: 6px; }
  .who  { font-size: 11px; font-weight: bold; margin-bottom: 4px; }
  .user .who { color: #58a6ff; } .bot .who { color: #3fb950; }
  #bar { display: flex; gap: 8px; padding: 12px 16px; background: #161b22;
         border-top: 1px solid #30363d; }
  #in { flex: 1; background: #0d1117; color: #e6edf3; border: 1px solid #30363d;
        border-radius: 8px; padding: 10px 12px; font: inherit; font-size: 14px; }
  #send { background: #238636; color: #fff; border: 0; border-radius: 8px;
          padding: 10px 18px; font: inherit; cursor: pointer; }
  #send:disabled { background: #30363d; cursor: wait; }
  button.mini { background: #21262d; color: #c9d1d9; border: 1px solid #30363d;
                border-radius: 6px; padding: 4px 10px; cursor: pointer; }
  .dots::after { content: ''; animation: d 1.2s steps(4) infinite; }
  @keyframes d { 0%{content:''} 25%{content:'.'} 50%{content:'..'} 75%{content:'...'} }
</style>
</head>
<body>
<header>
  <h1>asm-llm-aarch64</h1>
  <span class="sub">Qwen3-0.6B Q8_0 &middot; pure AArch64 NEON assembly &middot; zero libc</span>
  <label><input type="checkbox" id="think"> think</label>
  <button class="mini" id="clear">/clear</button>
</header>
<div id="log"></div>
<div id="bar">
  <input id="in" placeholder="Say something... (Enter to send)" autofocus>
  <button id="send">Send</button>
</div>
<script>
const sid = Math.random().toString(36).slice(2);
const log = document.getElementById('log');
const inp = document.getElementById('in');
const btn = document.getElementById('send');
const think = document.getElementById('think');
let thinking = false;

function add(who, text, meta) {
  const d = document.createElement('div');
  d.className = 'msg ' + (who === 'you' ? 'user' : 'bot');
  const w = document.createElement('div');
  w.className = 'who'; w.textContent = who;
  const t = document.createElement('div'); t.textContent = text;
  d.appendChild(w); d.appendChild(t);
  if (meta) { const m = document.createElement('div');
    m.className = 'meta'; m.textContent = meta; d.appendChild(m); }
  log.appendChild(d); log.scrollTop = log.scrollHeight;
  return t;
}

think.onchange = () => fetch('/cmd', {method:'POST',
  body: JSON.stringify({session: sid, cmd: think.checked ? '/think' : '/nothink'})});

document.getElementById('clear').onclick = async () => {
  await fetch('/cmd', {method:'POST', body: JSON.stringify({session: sid, cmd:'/clear'})});
  log.innerHTML = '';
};

async function send() {
  const text = inp.value.trim();
  if (!text || thinking) return;
  thinking = true; btn.disabled = true; inp.value = '';
  add('you', text);
  const pending = add('bot', '');
  pending.classList.add('dots');
  try {
    const r = await fetch('/chat', {method:'POST',
      body: JSON.stringify({session: sid, message: text})});
    const j = await r.json();
    pending.classList.remove('dots');
    pending.textContent = j.reply || '(no reply)';
    if (j.stats) { const m = document.createElement('div');
      m.className = 'meta'; m.textContent = j.stats;
      pending.parentElement.appendChild(m); }
  } catch (e) {
    pending.classList.remove('dots');
    pending.textContent = '[error] ' + e;
  }
  thinking = false; btn.disabled = false; inp.focus();
}
btn.onclick = send;
inp.onkeydown = e => { if (e.key === 'Enter') send(); };
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    if not os.path.exists(BINARY):
        raise SystemExit(f"missing {BINARY} — run `make arm64` first")
    if not os.path.exists(MODEL):
        raise SystemExit(f"missing {MODEL}")

    mgr = SessionManager(args.threads, args.max_tokens)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="text/html; charset=utf-8"):
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE)
            else:
                self._send(404, "not found", "text/plain")

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                self._send(400, '{"error":"bad json"}', "application/json")
                return
            sid = str(req.get("session", "default"))[:64]
            if self.path == "/chat":
                msg = str(req.get("message", ""))[:4000]
                try:
                    reply, stats = mgr.get(sid).turn(msg)
                    out = {"reply": reply, "stats": stats}
                except Exception as e:
                    mgr.drop(sid)
                    out = {"reply": f"[engine error: {e}] — session reset, try again",
                           "stats": ""}
                self._send(200, json.dumps(out), "application/json")
            elif self.path == "/cmd":
                cmd = str(req.get("cmd", ""))
                if cmd in ("/clear", "/think", "/nothink"):
                    try:
                        mgr.get(sid).command(cmd)
                    except Exception:
                        mgr.drop(sid)
                self._send(200, '{"ok":true}', "application/json")
            else:
                self._send(404, "not found", "text/plain")

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[web_chat] serving on http://{args.host}:{args.port} "
          f"(threads={args.threads}, max_tokens={args.max_tokens})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
