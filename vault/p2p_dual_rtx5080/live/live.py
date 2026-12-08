"""live.py: streaming completion for the test scripts. Writes prompt progress, the generated text as it arrives and the
final timings to live.log (watch with: tail -f live.log). Returns the final JSON (timings, content) like /completion."""
import json, os, time, urllib.request

LIVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live.log")

def _w(s):
    with open(LIVE, "a", encoding="utf-8") as f:
        f.write(s)

def header(text):
    _w(f"\n\n===== {time.strftime('%H:%M:%S')} {text} =====\n")

def complete(url, body, label=""):
    b = dict(body); b["stream"] = True; b["return_progress"] = True
    req = urllib.request.Request(url, data=json.dumps(b).encode(), headers={"content-type": "application/json"})
    _w(f"\n--- {time.strftime('%H:%M:%S')} {label} (n_predict={b.get('n_predict')}) ---\n")
    content, last, t0, last_pct = [], {}, time.time(), -1
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            d = json.loads(data)
            pp = d.get("prompt_progress")
            if pp and pp.get("total"):
                pct = int(100 * pp.get("processed", 0) / pp["total"])
                if pct // 10 != last_pct // 10:
                    _w(f"[prompt {pp.get('processed')}/{pp['total']} {pct}% {time.time()-t0:.1f}s] ")
                    last_pct = pct
            tok = d.get("content", "")
            if tok:
                content.append(tok); _w(tok)
            if d.get("stop") or d.get("timings"):
                last = d
    tm = last.get("timings", {})
    dn, da = tm.get("draft_n", 0), tm.get("draft_n_accepted", 0)
    _w(f"\n[fim: prompt {tm.get('prompt_n')} tok a {tm.get('prompt_per_second', 0):.0f} tok/s | gerados {tm.get('predicted_n')} a "
       f"{tm.get('predicted_per_second', 0):.1f} tok/s | MTP aceitos {da}/{dn} | {time.time()-t0:.1f}s]\n")
    last["content"] = "".join(content)
    return last

def chat(url, body, label=""):
    """Streaming /v1/chat/completions: thinking and answer go to live.log as they arrive. Returns
    {content, reasoning, timings, finish, usage}."""
    b = dict(body); b["stream"] = True; b["return_progress"] = True; b["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(url, data=json.dumps(b).encode(), headers={"content-type": "application/json"})
    _w(f"\n--- {time.strftime('%H:%M:%S')} {label} ---\n")
    content, reasoning, timings, finish, usage, t0, last_pct, mode = [], [], {}, None, None, time.time(), -1, None
    with urllib.request.urlopen(req, timeout=36000) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            d = json.loads(data)
            pp = d.get("prompt_progress")
            if pp and pp.get("total"):
                pct = int(100 * pp.get("processed", 0) / pp["total"])
                if pct // 10 != last_pct // 10:
                    _w(f"[prompt {pp.get('processed')}/{pp['total']} {pct}% {time.time()-t0:.1f}s] ")
                    last_pct = pct
            if d.get("timings"):
                timings = d["timings"]
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                rc, ct = delta.get("reasoning_content"), delta.get("content")
                if rc:
                    if mode != "r": _w("\n[pensando] "); mode = "r"
                    reasoning.append(rc); _w(rc)
                if ct:
                    if mode != "c": _w("\n[resposta] "); mode = "c"
                    content.append(ct); _w(ct)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    tm = timings
    dn, da = tm.get("draft_n", 0), tm.get("draft_n_accepted", 0)
    _w(f"\n[fim: prompt {tm.get('prompt_n')} tok a {tm.get('prompt_per_second', 0):.0f} tok/s | gerados {tm.get('predicted_n')} a "
       f"{tm.get('predicted_per_second', 0):.1f} tok/s | MTP aceitos {da}/{dn} | {time.time()-t0:.1f}s]\n")
    return {"content": "".join(content), "reasoning": "".join(reasoning), "timings": timings, "finish": finish, "usage": usage}
