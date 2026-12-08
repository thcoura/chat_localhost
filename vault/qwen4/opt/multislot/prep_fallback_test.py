#!/usr/bin/env python3
"""Functional check of the LLAMA_DECODE_PREP launch and fallback paths (2026-12-08, implementation12.md).

Run through ms_full_run.sh with CLIENT=this file (the wrapper starts and stops the server and passes
OUT --port P --n N --ctx C --server-pid PID --label L, the extra options are ignored).
Short prompts (~3K tokens each, distinct slices of ctx1m/context.txt), temperature 0, fixed seed, cache_prompt false.

phase D (deterministic, the four requests leave together in a fixed order):
  slot 0: n_predict 400 with the stop strings "DOCUMENTO B" and "Pergunta" (stops on a string), slot 1: n_predict 48 (stops on max_tokens),
  slots 2 and 3: n_predict 256. While all four generate, the prepared batch holds all of them; when slot 0 or 1 stops,
  the next prepared batch has fewer slots.
phase E (arrival): slots 0-2 get new requests (n_predict 256, 200, 160), slot 3 gets one once slot 2 has streamed 40
  tokens: its prompt enters while three generate (the prepare is refused while a prompt is pending, a batch built
  before the arrival is dropped).
Each record: md5 of the content, tokens_predicted, stop type, stopping word. The md5 of phase D must be the same with
the switch off, on, and on with forced drops (LLAMA_DECODE_PREP_FORCE_DROP). Phase E depends on the arrival step.
"""
import argparse, hashlib, json, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--port", type=int, default=8081)
ap.add_argument("--label", default="")
args, _ = ap.parse_known_args()
BASE = f"http://127.0.0.1:{args.port}"
CTX = open("$MODELS_DIR/qwen4/ctx1m/context.txt", encoding="utf-8").read()
Q = "\n\nPergunta: explique em detalhe, em parágrafos, o que o texto acima faz.\nResposta:"
fout = open(args.out, "a", encoding="utf-8")
lock = threading.Lock()


def prompt(k):
    return CTX[k * 10000: k * 10000 + 10000] + Q


def stream(phase, slot, text, n_predict, stop=None, on_token=None):
    body = {"prompt": text, "id_slot": slot, "n_predict": n_predict, "temperature": 0, "seed": 42, "cache_prompt": False,
            "stream": True, "ignore_eos": stop is None}
    if stop:
        body["stop"] = stop
    req = urllib.request.Request(BASE + "/completion", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json", "accept": "text/event-stream"})
    rec = {"phase": phase, "slot": slot, "n_predict": n_predict, "stop": stop}
    content, n_chunks, final = [], 0, None
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                d = json.loads(line[6:])
                if d.get("content"):
                    content.append(d["content"])
                    n_chunks += 1
                    if on_token:
                        on_token(n_chunks)
                if d.get("stop"):
                    final = d
                    break
        txt = "".join(content)
        rec.update(status=200, md5=hashlib.md5(txt.encode()).hexdigest()[:8], chars=len(txt),
                   tokens=final.get("tokens_predicted") if final else None, stop_type=final.get("stop_type") if final else None,
                   stopping_word=final.get("stopping_word") if final else None,
                   draft=(final or {}).get("timings", {}).get("draft_n"), head=txt[:80], tail=txt[-60:])
        if final is None:
            rec["error"] = "no final chunk"
    except Exception as e:  # noqa: BLE001
        rec.update(status=-1, error=repr(e)[:200])
    rec["wall"] = round(time.time() - t0, 2)
    with lock:
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
    return rec


def run(jobs):
    res = [None] * len(jobs)
    th = []
    for i, (delay, fn) in enumerate(jobs):
        def w(i=i, delay=delay, fn=fn):
            if delay:
                time.sleep(delay)
            res[i] = fn()
        t = threading.Thread(target=w)
        t.start()
        th.append(t)
    for t in th:
        t.join()
    return res


# phase D
d = run([
    (0.00, lambda: stream("D", 0, prompt(0), 400, stop=["DOCUMENTO B", "Pergunta"])),
    (0.05, lambda: stream("D", 1, prompt(1), 48)),
    (0.10, lambda: stream("D", 2, prompt(2), 256)),
    (0.15, lambda: stream("D", 3, prompt(3), 256)),
])
# phase E
arrived = threading.Event()


def gate(n):
    if n >= 40:
        arrived.set()


def late():
    arrived.wait(120)
    return stream("E", 3, prompt(7), 200)


e = run([
    (0.00, lambda: stream("E", 0, prompt(4), 256)),
    (0.05, lambda: stream("E", 1, prompt(5), 200)),
    (0.10, lambda: stream("E", 2, prompt(6), 160, on_token=gate)),
    (0.00, late),
])
errs = [r for r in d + e if r is None or r.get("status") != 200 or "error" in r]
for r in d + e:
    print(f"{r['phase']} slot {r['slot']} n_predict {r['n_predict']} tokens {r.get('tokens')} stop {r.get('stop_type')} "
          f"word {r.get('stopping_word')!r} md5 {r.get('md5')} draft {r.get('draft')} head {r.get('head', '')[:50]!r}")
print(f"RESULT {'PASS' if not errs else 'FAIL'} errors={len(errs)} D_md5={','.join(r.get('md5') or '-' for r in d)}")
