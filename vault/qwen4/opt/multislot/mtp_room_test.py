#!/usr/bin/env python3
"""MTP draft context room and draft-state restore with four agents (2026-12-08, implementation10.md).

Reproduces the two failures of the AIME continuation phase of 2026-12-08 at the real sizes of the candidate set
(LLAMA_MTP_N_CTX=65536, LLAMA_MTP_KV_WINDOW=16384, 4 slots), in about a minute:
  phase 1: three ~20.5K-token prompts are prefilled while a fourth slot generates (512-token prompt batches, so the
           draft catches up the last 16384 prompt positions of each densely), then the fourth slot gets its own
           ~20.5K prompt while the three generate. The draft cells of the four sequences pass 65536 (the window keeps
           16384-18944 per sequence) and the draft decode finds no memory slot. Before the fix: HTTP 500 for every
           running request ("failed to process speculative batch").
  phase 2: slot 0 gets an unrelated short request (conversation 0 goes to the RAM prompt cache), slots 1-3 extend their own conversations by 600 tokens, and then
           conversation 0 again, while slots 1-3 hold their long conversations: a draft state of ~16-19K cells is
           restored into what they leave. Then conversations 1-3 come back at once, each on another slot. Before
           the fix: "failed to find N available cells", the restore falls back to a full prefill and purges idle
           slots of other conversations.
Pass: every request answers HTTP 200 with all its tokens and the server is alive at the end. The wrapper
(mtp_room_test.sh) also checks the server log.
usage: mtp_room_test.py PORT OUT.jsonl
"""
import hashlib, json, sys, threading, time, urllib.error, urllib.request

PORT, OUT = int(sys.argv[1]), sys.argv[2]
BASE = f"http://127.0.0.1:{PORT}"
SRC = "$MODELS_DIR/qwen4/prompts/code_300k.txt"
N_P, N_GEN1, N_GEN2, N_Z = 20480, 2500, 256, 1500
fout = open(OUT, "a", encoding="utf-8")
lock = threading.Lock()
fails = []


def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def tok(text):
    return post("/tokenize", {"content": text})["tokens"]


def complete(name, phase, slot, prompt, n_predict, res=None):
    body = {"prompt": prompt, "id_slot": slot, "n_predict": n_predict, "temperature": 0, "ignore_eos": True,
            "cache_prompt": True, "return_tokens": True}
    t0 = time.time()
    rec = {"phase": phase, "name": name, "slot": slot, "prompt_tokens": len(prompt), "n_predict": n_predict}
    try:
        d = post("/completion", body)
        tm = d.get("timings", {})
        rec.update(status=200, tokens=d["tokens_predicted"], cached=d.get("tokens_cached", 0), prompt_n=tm.get("prompt_n"),
                   draft_n=tm.get("draft_n"), draft_acc=tm.get("draft_n_accepted"), tps=round(tm.get("predicted_per_second", 0), 1),
                   md5=hashlib.md5(d["content"].encode()).hexdigest()[:8], head=d["content"][:60], gen=d.get("tokens", []))
        if rec["tokens"] != n_predict:
            rec["error"] = f"short answer {rec['tokens']} of {n_predict}"
    except urllib.error.HTTPError as e:
        rec.update(status=e.code, error=e.read().decode(errors="replace")[:200])
    except Exception as e:  # noqa: BLE001
        rec.update(status=-1, error=repr(e)[:200])
    rec["wall"] = round(time.time() - t0, 1)
    with lock:
        if "error" in rec:
            fails.append(name)
        out = {k: v for k, v in rec.items() if k != "gen"}
        fout.write(json.dumps(out) + "\n"); fout.flush()
        print(f"[{time.strftime('%H:%M:%S')}] {phase} {name:14s} slot {slot} status {rec['status']} prompt {len(prompt)} "
              f"cached {rec.get('cached')} prompt_n {rec.get('prompt_n')} tokens {rec.get('tokens')} "
              f"draft {rec.get('draft_acc')}/{rec.get('draft_n')} md5 {rec.get('md5')} {rec.get('error', '')}", flush=True)
    if res is not None:
        res[name] = rec
    return rec


def run(threads):
    [t.start() for t in threads]; [t.join() for t in threads]


code = tok(open(SRC, encoding="utf-8").read())
assert len(code) >= 4 * 21000, len(code)
tail = tok("\n\nExplique em detalhes o que o código acima faz.")
P = [tok(f"Trecho {i} de um projeto em C++.\n") + code[i * 21000: i * 21000 + N_P] + tail for i in range(4)]
print(f"[{time.strftime('%H:%M:%S')}] START prompts {[len(p) for p in P]}", flush=True)

# phase 1: Z generates on slot 3 while P0-P2 are prefilled, then P3 comes in while P0-P2 generate
r1 = {}
z = threading.Thread(target=complete, args=("Z", "p1", 3, tok("Escreva os números de 1 a 3000 por extenso, um por linha:\n"), N_Z, r1))
z.start(); time.sleep(0.5)
th = [threading.Thread(target=complete, args=(f"P{i}", "p1", i, P[i], N_GEN1, r1)) for i in range(3)]
[t.start() for t in th]
z.join()
p3 = threading.Thread(target=complete, args=("P3", "p1", 3, P[3], N_GEN1, r1)); p3.start()
[t.join() for t in th]; p3.join()

# phase 2a: slot 0 takes a short unrelated request (conversation 0 goes to the RAM cache), then conversation 0 comes
# back on slot 0 while slots 1-3 still hold their long conversations: its draft state does not fit in what they leave
r2 = {}
cont = []
for i in range(4):
    g = r1.get(f"P{i}", {}).get("gen") or []
    cont.append(P[i] + g + tok("\n\nResuma o que foi dito acima em uma frase."))
complete("S0", "p2", 0, tok("Diga apenas: olá."), 8)
# slots 1-3 go on with their own conversations in place, so each keeps a dense draft window of 16384-18944 cells
ext = {}
run([threading.Thread(target=complete, args=(f"E{i}", "p2", i, cont[i], 600, ext)) for i in range(1, 4)])
for i in range(1, 4):
    cont[i] = cont[i] + (ext.get(f"E{i}", {}).get("gen") or []) + tok("\n\nAgora resuma tudo em uma frase.")
# conversation 0 (a draft state of 16384 cells or more) comes back on slot 0 into the <= 16384 cells the others leave
complete("C0", "p2", 0, cont[0], N_GEN2, r2)
# phase 2b: the other three conversations come back at once, each on another slot (save and restore cross each other)
run([threading.Thread(target=complete, args=(f"C{i}", "p2", 1 + i % 3, cont[i], N_GEN2, r2)) for i in range(1, 4)])

alive = True
try:
    post("/tokenize", {"content": "ok"}, timeout=10)
except Exception:  # noqa: BLE001
    alive = False
restored = sum(1 for r in r2.values() if r.get("prompt_n") is not None and r["prompt_n"] < 2048)
print(f"[{time.strftime('%H:%M:%S')}] RESULT {'PASS' if not fails and alive else 'FAIL'} failed={fails} server_alive={alive} "
      f"phase2_restored_from_cache={restored}/4", flush=True)
