#!/usr/bin/env python3
"""leak_full.py OUT.json --b 1|2
Item 2 of implementation6 (gate O7 at full context): does the CONTENT of another conversation reach P0?
One server per B variant, the SAME request sequence in both servers, only the text of B changes:
  step seq   : B (fresh, ~200K token ids, slot 1, temp 0, ignore_eos, 64 tokens) runs to completion, then P0
               (~200K token ids, slot 0, cache_prompt false, temp 0, 64 tokens, n_probs 20).
  step conc  : B again (cache_prompt true: reuses its slot, temp 0, ignore_eos, NB tokens); P0 (cache_prompt false,
               full prefill) is sent when B has streamed TRIG tokens, so B generates during P0's prefill and generation.
  step conc8 : as conc with temperature 0.8 and fixed seeds for both (P0 seed 1234, B seed 42).
B1 and B2 have exactly the same token count (T ids), different text. Every step of server b=1 is compared with the
same step of server b=2: the histories differ only in the content of B.
Slot text goes live to live_slot0.txt / live_slot1.txt (appended, never truncated)."""
import argparse, json, sys, threading, time

sys.path.insert(0, "$MODELS_DIR/qwen4/results/multislot")
from leak_test import post, stream  # noqa: E402

T = 200000          # B and P0 context length in token ids
NB = 64             # B generated tokens, step seq
NB_CONC = 1600      # B generated tokens, conc steps (P0 must finish well before)
TRIG = 64
NP0 = 64
NPROBS = 20
CTX = "$MODELS_DIR/qwen4/ctx1m/context.txt"


def log(msg):
    print(f"[{time.strftime('%T')}] {msg}", flush=True)


def run_conc(bbody, pbody, lab):
    ev = threading.Event()
    bres = {}
    st = {"bchunks": 0}

    def onb(n):
        st["bchunks"] = n
        if n == TRIG:
            ev.set()

    def runb():
        bres["r"] = stream(bbody, 1, lab + " B", on_chunk=onb)
        ev.set()

    th = threading.Thread(target=runb)
    th.start()
    if not ev.wait(300):
        raise RuntimeError("B did not reach the trigger")
    st["b_at_p0_send"] = st["bchunks"]
    rp = stream(pbody, 0, lab + " P0")
    st["b_at_p0_end"] = st["bchunks"]
    th.join(900)
    rb = bres.get("r", {})
    ok = rb.get("tokens_predicted") is not None and st["b_at_p0_end"] < rb["tokens_predicted"]
    st["b_generating_whole_p0"] = ok
    log(f"{lab}: B chunks at P0 send {st['b_at_p0_send']}, at P0 end {st['b_at_p0_end']}, B total "
        f"{rb.get('tokens_predicted')} stop {rb.get('stop_type')}" + ("" if ok else "  WARNING: B not generating for all of P0"))
    return rb, rp, st


def keep(r, keys):
    return {k: r.get(k) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--b", type=int, choices=[1, 2], required=True)
    a = ap.parse_args()
    ctx = open(CTX, encoding="utf-8", errors="replace").read()
    p0_ids = post("/tokenize", {"content": ctx[0:760000]})["tokens"]
    q_ids = post("/tokenize", {"content": "\n\nResuma em português, em tópicos, o que o texto acima contém:"})["tokens"]
    b1 = post("/tokenize", {"content": ctx[1000000:1760000]})["tokens"]
    b2 = post("/tokenize", {"content": ctx[2200000:2960000]})["tokens"]
    if min(len(p0_ids), len(b1), len(b2)) < T:
        log(f"FAILED: not enough tokens p0 {len(p0_ids)} b1 {len(b1)} b2 {len(b2)}")
        return 2
    p0 = p0_ids[:T] + q_ids
    b1, b2 = b1[:T], b2[:T]
    btok = b1 if a.b == 1 else b2
    common = sum(1 for x, y in zip(b1, b2) if x == y)
    log(f"b={a.b}: P0 {len(p0)} ids, B1 {len(b1)} ids, B2 {len(b2)} ids, positions with the same id {common}")
    out = {"b": a.b, "T": T, "P0_tokens": len(p0), "common_ids": common, "steps": {}}
    pkeys = ("md5", "content", "probs", "tokens_predicted", "stop_type", "timings", "chunks", "tokens_ids")
    bkeys = ("md5", "tokens_predicted", "stop_type", "timings", "chunks")

    def bbody(n, cache, temp):
        return {"prompt": btok, "n_predict": n, "temperature": temp, "seed": 42, "cache_prompt": cache, "id_slot": 1,
                "ignore_eos": True, "stream": True}

    def pbody(temp):
        return {"prompt": p0, "n_predict": NP0, "temperature": temp, "seed": 1234, "cache_prompt": False, "id_slot": 0,
                "n_probs": NPROBS, "stream": True}

    lab = f"leak_full b{a.b} seq"
    rb = stream(bbody(NB, False, 0), 1, lab + " B")
    log(f"{lab}: B done {rb['tokens_predicted']} tokens stop {rb['stop_type']} md5 {rb['md5'][:8]}")
    rp = stream(pbody(0), 0, lab + " P0")
    log(f"{lab}: P0 md5 {rp['md5'][:8]} tokens {rp['tokens_predicted']} probs {len(rp['probs'])} "
        f"prompt {rp['timings'] and rp['timings'].get('prompt_n')} at {rp['timings'] and rp['timings'].get('prompt_per_second')}")
    out["steps"]["seq"] = {"B": keep(rb, bkeys), "P0": keep(rp, pkeys)}
    json.dump(out, open(a.out, "w"), ensure_ascii=False)

    for name, temp in (("conc", 0), ("conc8", 0.8)):
        lab = f"leak_full b{a.b} {name}"
        rb, rp, st = run_conc(bbody(NB_CONC, True, temp), pbody(temp), lab)
        log(f"{lab}: P0 md5 {rp['md5'][:8]} tokens {rp['tokens_predicted']} probs {len(rp['probs'])} "
            f"prompt {rp['timings'] and rp['timings'].get('prompt_n')} at {rp['timings'] and rp['timings'].get('prompt_per_second')}"
            f" | B prompt {rb.get('timings') and rb['timings'].get('prompt_n')}")
        out["steps"][name] = {"B": keep(rb, bkeys), "P0": keep(rp, pkeys), "state": st}
        json.dump(out, open(a.out, "w"), ensure_ascii=False)

    log(f"LEAK FULL DONE b={a.b}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
