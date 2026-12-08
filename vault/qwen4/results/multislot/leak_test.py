#!/usr/bin/env python3
"""leak_test.py OUT.json --mode seq|conc --b 1|2 [--label L]
Step 1 of fullctx: does the CONTENT of another conversation reach P0 (temperature 0)?
B1/B2: token-id prompts with EXACTLY the same length (T tokens), different text, sent on slot 1, ignore_eos (same
number of generated tokens in both variants). P0: same text prompt on slot 0, n_predict 64, n_probs 20, temp 0.
  seq : B runs to completion (n_predict NB_SEQ), then P0.
  conc: B starts (n_predict NB_CONC), P0 is sent when B has streamed exactly TRIG tokens; B keeps generating during P0.
Slot 0 text is appended live to live_slot0.txt (slot 1 to live_slot1.txt): header line, text, footer."""
import argparse, hashlib, json, sys, threading, time, urllib.request

U = "http://127.0.0.1:8081"
LIVE = "$MODELS_DIR/qwen4/results/multislot"
T = 3600            # B prompt length in tokens (both variants)
NB_SEQ = 128        # B generated tokens, sequential variant
NB_CONC = 1500      # B generated tokens, concurrent variant (P0 must finish well before)
TRIG = 64           # conc: P0 released when B has streamed this many tokens
NP0 = 64
NPROBS = 20


def post(path, body, timeout=600):
    req = urllib.request.Request(U + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def stream(body, slot, label, on_chunk=None):
    """streaming /completion; returns dict with content, per-token probs, timings, chunk times"""
    rec = {"slot": slot, "chunks": 0, "probs": [], "t_send": time.time()}
    live = open(f"{LIVE}/live_slot{slot}.txt", "a", encoding="utf-8")
    plen = len(body["prompt"])
    live.write(f"\n\n===== [{time.strftime('%H:%M:%S')}] leak_test {label} | slot {slot} | prompt de {plen} "
               f"{'tokens' if isinstance(body['prompt'], list) else 'caracteres'} | n_predict {body['n_predict']} =====\n")
    live.flush()
    text, final, toks = [], {}, []
    req = urllib.request.Request(U + "/completion", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json", "accept": "text/event-stream"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            pl = line[5:].strip()
            if pl == "[DONE]":
                break
            ch = json.loads(pl)
            if "error" in ch:
                rec["error"] = ch["error"]
                break
            c = ch.get("content") or ""
            if c or ch.get("completion_probabilities"):
                rec["chunks"] += 1
                if rec["chunks"] == 1:
                    rec["t_first"] = time.time()
                    live.write(f"[{time.strftime('%H:%M:%S')}] primeiro token depois de {rec['t_first'] - rec['t_send']:.2f} s\n")
                text.append(c)
                live.write(c)
                live.flush()
                for p in ch.get("completion_probabilities") or []:
                    rec["probs"].append(p)
                if "tokens" in ch and ch["tokens"]:
                    toks.extend(ch["tokens"])
                if on_chunk:
                    on_chunk(rec["chunks"])
            if ch.get("stop"):
                final = ch
                break
    rec["t_end"] = time.time()
    rec["content"] = "".join(text)
    rec["md5"] = hashlib.md5(rec["content"].encode()).hexdigest()
    rec["tokens_ids"] = toks
    rec["timings"] = final.get("timings")
    rec["tokens_predicted"] = final.get("tokens_predicted")
    rec["stop_type"] = final.get("stop_type")
    rec["final_keys"] = sorted(final.keys())
    live.write(f"\n===== [{time.strftime('%H:%M:%S')}] fim: {rec['chunks']} trechos, {rec['tokens_predicted']} tokens, "
               f"{rec['t_end'] - rec['t_send']:.2f} s, md5 {rec['md5'][:8]} =====\n")
    live.close()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--mode", choices=["seq", "conc", "alone"], required=True)
    ap.add_argument("--b", type=int, choices=[1, 2], required=True)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    lab = a.label or f"{a.mode}_b{a.b}"
    p20 = open("$MODELS_DIR/qwen4/prompts/prompt_20k.txt", encoding="utf-8", errors="replace").read()
    ctx = open("$MODELS_DIR/qwen4/ctx1m/context.txt", encoding="utf-8", errors="replace").read()
    p0 = p20[:6000] + "\n\nResumo:"
    # B1 and B2: two distant slices of the 1M context file (different content), both disjoint from P0
    b1_text = ctx[500000:500000 + 30000]
    b2_text = ctx[2500000:2500000 + 30000]
    t1 = post("/tokenize", {"content": b1_text})["tokens"]
    t2 = post("/tokenize", {"content": b2_text})["tokens"]
    tp0 = post("/tokenize", {"content": p0})["tokens"]
    if len(t1) < T or len(t2) < T:
        print(f"FAILED: not enough tokens b1 {len(t1)} b2 {len(t2)}", flush=True)
        return 2
    b1, b2 = t1[:T], t2[:T]
    btok = b1 if a.b == 1 else b2
    common = sum(1 for x, y in zip(b1, b2) if x == y)
    print(f"[{time.strftime('%T')}] {lab}: P0 {len(tp0)} tokens, B1 {len(b1)} tokens, B2 {len(b2)} tokens, "
          f"positions with the same id {common}", flush=True)
    bbody = {"prompt": btok, "n_predict": NB_SEQ if a.mode == "seq" else NB_CONC, "temperature": 0, "seed": 42,
             "cache_prompt": False, "id_slot": 1, "ignore_eos": True, "stream": True}
    pbody = {"prompt": p0, "n_predict": NP0, "temperature": 0, "seed": 42, "cache_prompt": False, "id_slot": 0,
             "n_probs": NPROBS, "stream": True}
    out = {"label": lab, "mode": a.mode, "b": a.b, "T": T, "P0_tokens": len(tp0), "common_ids": common}
    if a.mode == "alone":
        rb = {}
        rp = stream(pbody, 0, lab + " P0")
    elif a.mode == "seq":
        rb = stream(bbody, 1, lab + " B")
        print(f"[{time.strftime('%T')}] B done: {rb['tokens_predicted']} tokens stop {rb['stop_type']} md5 {rb['md5'][:8]}", flush=True)
        rp = stream(pbody, 0, lab + " P0")
    else:
        ev = threading.Event()
        bres = {}
        state = {"b_at_p0_send": None, "b_at_p0_end": None, "bchunks": 0}

        def onb(n):
            state["bchunks"] = n
            if n == TRIG:
                ev.set()

        def runb():
            bres["r"] = stream(bbody, 1, lab + " B", on_chunk=onb)
            ev.set()

        th = threading.Thread(target=runb)
        th.start()
        if not ev.wait(120):
            print("FAILED: B did not reach the trigger", flush=True)
            return 3
        state["b_at_p0_send"] = state["bchunks"]
        rp = stream(pbody, 0, lab + " P0")
        state["b_at_p0_end"] = state["bchunks"]
        th.join(600)
        rb = bres.get("r", {})
        out.update(state)
        print(f"[{time.strftime('%T')}] B chunks at P0 send {state['b_at_p0_send']}, at P0 end {state['b_at_p0_end']}, "
              f"B total {rb.get('tokens_predicted')} stop {rb.get('stop_type')}", flush=True)
        if state["b_at_p0_end"] is None or rb.get("tokens_predicted") is None or state["b_at_p0_end"] >= rb["tokens_predicted"]:
            print("WARNING: B was not generating for the whole duration of P0", flush=True)
    out["B"] = {k: rb.get(k) for k in ("md5", "tokens_predicted", "stop_type", "timings", "chunks")}
    out["P0"] = {k: rp.get(k) for k in ("md5", "content", "probs", "tokens_predicted", "stop_type", "timings", "chunks",
                                        "final_keys", "tokens_ids")}
    print(f"[{time.strftime('%T')}] P0 md5 {rp['md5'][:8]} tokens {rp['tokens_predicted']} chunks {rp['chunks']} "
          f"probs entries {len(rp['probs'])} final keys {rp['final_keys']}", flush=True)
    json.dump(out, open(a.out, "w"), ensure_ascii=False)
    print(f"[{time.strftime('%T')}] LEAK DONE {lab}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
