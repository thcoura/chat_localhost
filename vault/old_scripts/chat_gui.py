#!/usr/bin/env python3
"""
chat_gui.py — GUI de chat web para servidores OpenAI-compatíveis (vLLM / llama.cpp)
==================================================================================
Stdlib only. Serve uma página de chat E faz proxy da API — o navegador fala só
com esta origem, então não há CORS nem necessidade de reiniciar o backend.

Uso:
  python3 chat_gui.py                                   # backend vLLM :8001, GUI :8080
  python3 chat_gui.py --backend http://localhost:8000   # aponta pro llama.cpp
  python3 chat_gui.py --port 9000

Depois abra:  http://localhost:8080  (ou http://<IP-LAN>:8080)
"""
from __future__ import annotations
import argparse, http.server, json, urllib.request, urllib.error

BACKEND = "http://localhost:8001"

INDEX_HTML = r"""<!doctype html>
<html lang="pt-br"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chat · Local LLM</title>
<style>
  :root{--bg:#0d1117;--panel:#161b22;--border:#30363d;--fg:#e6edf3;--dim:#8b949e;
        --accent:#2f81f7;--user:#1f6feb;--think:#6e7681}
  *{box-sizing:border-box} html,body{margin:0;height:100%}
  body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif;
       display:flex;flex-direction:column}
  header{background:var(--panel);border-bottom:1px solid var(--border);padding:10px 16px;
         display:flex;gap:12px;align-items:center;flex-wrap:wrap}
  header b{font-size:15px} .tag{color:var(--dim);font-size:12px}
  header .ctl{display:flex;gap:6px;align-items:center;font-size:13px;color:var(--dim)}
  input,select,textarea,button{background:var(--bg);color:var(--fg);border:1px solid var(--border);
         border-radius:6px;padding:6px 8px;font:inherit}
  input[type=range]{padding:0}
  #chat{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:14px;max-width:900px;
        width:100%;margin:0 auto}
  .msg{display:flex;gap:10px} .msg .who{flex:0 0 34px;height:34px;border-radius:50%;display:grid;
        place-items:center;font-size:13px;font-weight:600}
  .user .who{background:var(--user)} .assistant .who{background:#238636}
  .bubble{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:10px 14px;
          white-space:pre-wrap;word-wrap:break-word;overflow-x:auto;flex:1}
  .user .bubble{background:#132a4d;border-color:#1f4e8a}
  .think{color:var(--think);font-style:italic;border-left:2px solid var(--think);padding-left:10px;
         margin:4px 0;white-space:pre-wrap}
  details.think-wrap{margin:2px 0 8px} details.think-wrap summary{cursor:pointer;color:var(--dim);font-size:12px}
  footer{border-top:1px solid var(--border);background:var(--panel);padding:12px;display:flex;gap:10px;
         max-width:900px;width:100%;margin:0 auto}
  #prompt{flex:1;resize:none;min-height:44px;max-height:200px}
  #send{background:var(--accent);border-color:var(--accent);font-weight:600;padding:0 18px;cursor:pointer}
  #send:disabled{opacity:.5;cursor:default}
  code,pre{font-family:ui-monospace,Menlo,Consolas,monospace}
  pre{background:#0b0f14;border:1px solid var(--border);border-radius:6px;padding:10px;overflow-x:auto}
  .err{color:#f85149}
</style></head><body>
<header>
  <b>💬 Local LLM</b><span class="tag" id="modeltag">…</span>
  <span class="ctl">temp <input type="range" id="temp" min="0" max="1.5" step="0.1" value="0.7" style="width:90px"><span id="tempv">0.7</span></span>
  <span class="ctl"><label><input type="checkbox" id="think" checked> thinking</label></span>
  <span class="ctl"><label>sys <input id="sys" placeholder="system prompt (opcional)" style="width:200px"></label></span>
  <button id="clear" style="margin-left:auto">limpar</button>
</header>
<div id="chat"></div>
<footer>
  <textarea id="prompt" placeholder="Escreva… (Enter envia · Shift+Enter quebra linha)"></textarea>
  <button id="send">Enviar</button>
</footer>
<script>
const chat=document.getElementById('chat'), promptEl=document.getElementById('prompt'),
      sendBtn=document.getElementById('send'), tempEl=document.getElementById('temp'),
      tempv=document.getElementById('tempv'), thinkEl=document.getElementById('think'),
      sysEl=document.getElementById('sys');
let MODEL='', history=[], busy=false;
tempEl.oninput=()=>tempv.textContent=tempEl.value;

fetch('/api/config').then(r=>r.json()).then(c=>{MODEL=c.model;
  document.getElementById('modeltag').textContent=c.model+' · '+c.backend;});

function esc(s){return s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
function render(el,text){
  // tokeniza em: blocos <think>…</think>, code fences e texto puro
  let html='', last=0, m;
  const re=/<think>([\s\S]*?)(?:<\/think>|$)|```(\w*)\n?([\s\S]*?)```/g;
  while((m=re.exec(text))!==null){
    html+=esc(text.slice(last,m.index));
    if(m[1]!==undefined){
      html+=`<details class="think-wrap" open><summary>🧠 raciocínio</summary><div class="think">${esc(m[1])}</div></details>`;
    }else{
      html+=`<pre><code>${esc(m[3]||'')}</code></pre>`;
    }
    last=re.lastIndex;
  }
  html+=esc(text.slice(last));
  el.innerHTML=html;
}
function renderMsg(el,reasoning,content){
  // reasoning_content (campo separado do llama.cpp) vira bloco 🧠; content é renderizado normal
  let html='';
  if(reasoning) html+=`<details class="think-wrap" open><summary>🧠 raciocínio</summary><div class="think">${esc(reasoning)}</div></details>`;
  const tmp=document.createElement('div'); render(tmp,content); html+=tmp.innerHTML;
  el.innerHTML=html;
}
function addMsg(role,text){
  const wrap=document.createElement('div');wrap.className='msg '+role;
  wrap.innerHTML=`<div class="who">${role==='user'?'você':'AI'}</div><div class="bubble"></div>`;
  const bub=wrap.querySelector('.bubble');
  if(role==='user'){bub.textContent=text;}else{render(bub,text);}
  chat.appendChild(wrap);chat.scrollTop=chat.scrollHeight;return bub;
}
async function send(){
  const text=promptEl.value.trim(); if(!text||busy)return;
  busy=true;sendBtn.disabled=true;promptEl.value='';
  addMsg('user',text); history.push({role:'user',content:text});
  const bub=addMsg('assistant',''); let acc='', reasoning='';
  const msgs=[]; if(sysEl.value.trim())msgs.push({role:'system',content:sysEl.value.trim()});
  msgs.push(...history);
  const body={model:MODEL,messages:msgs,temperature:parseFloat(tempEl.value),stream:true,max_tokens:2048};
  if(!thinkEl.checked)body.chat_template_kwargs={enable_thinking:false};
  try{
    const r=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    if(!r.ok){bub.innerHTML=`<span class="err">HTTP ${r.status}: ${esc(await r.text()).slice(0,400)}</span>`;busy=false;sendBtn.disabled=false;return;}
    const reader=r.body.getReader(),dec=new TextDecoder(); let buf='';
    while(true){const {done,value}=await reader.read(); if(done)break;
      buf+=dec.decode(value,{stream:true}); const lines=buf.split('\n'); buf=lines.pop();
      for(const ln of lines){const s=ln.trim(); if(!s.startsWith('data:'))continue;
        const d=s.slice(5).trim(); if(d==='[DONE]')continue;
        try{const j=JSON.parse(d); const dl=j.choices?.[0]?.delta||{}; if(dl.reasoning_content)reasoning+=dl.reasoning_content; if(dl.content)acc+=dl.content; if(dl.reasoning_content||dl.content){renderMsg(bub,reasoning,acc);chat.scrollTop=chat.scrollHeight;}}catch(e){}
      }
    }
    history.push({role:'assistant',content:acc});
  }catch(e){bub.innerHTML=`<span class="err">${esc(String(e))}</span>`;}
  busy=false;sendBtn.disabled=false;promptEl.focus();
}
sendBtn.onclick=send;
promptEl.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send();}});
document.getElementById('clear').onclick=()=>{history=[];chat.innerHTML='';};
promptEl.focus();
</script></body></html>"""


def detect_model() -> str:
    try:
        with urllib.request.urlopen(BACKEND + "/v1/models", timeout=5) as r:
            return json.load(r)["data"][0]["id"]
    except Exception:
        return "unknown"


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):  # silêncio no console
        pass

    def _send(self, code, ctype, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/index"):
            self._send(200, "text/html; charset=utf-8", INDEX_HTML.encode())
        elif self.path == "/api/config":
            body = json.dumps({"model": detect_model(), "backend": BACKEND}).encode()
            self._send(200, "application/json", body)
        else:
            self._send(404, "text/plain", b"not found")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self._send(404, "text/plain", b"not found")
            return
        length = int(self.headers.get("Content-Length", 0))
        data = self.rfile.read(length)
        req = urllib.request.Request(
            BACKEND + "/v1/chat/completions", data=data,
            headers={"Content-Type": "application/json"})
        try:
            resp = urllib.request.urlopen(req, timeout=900)
        except urllib.error.HTTPError as e:
            self._send(e.code, "application/json", e.read())
            return
        except Exception as e:
            self._send(502, "application/json", json.dumps({"error": str(e)}).encode())
            return
        # streaming passthrough (SSE)
        self.send_response(200)
        self.send_header("Content-Type", resp.headers.get("Content-Type", "text/event-stream"))
        self.end_headers()
        try:
            while True:
                chunk = resp.read(512)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    global BACKEND
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=BACKEND, help="URL do servidor OpenAI-compatível")
    ap.add_argument("--port", type=int, default=8080, help="porta da GUI")
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()
    BACKEND = args.backend.rstrip("/")
    print(f"Backend : {BACKEND}  (modelo: {detect_model()})")
    print(f"GUI     : http://localhost:{args.port}  ·  http://<IP-LAN>:{args.port}")
    srv = http.server.ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
