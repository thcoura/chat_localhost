#!/usr/bin/env python3
"""Functional test of LLAMA_SERVER_CTX_GUARD=1 (F8.2) on a server with a small shared context (e.g. CTX=65536).
Run through ms_full_run.sh: CLIENT=.../ctx_guard_test.py ms_full_run.sh LABEL 4 CTX=65536 LLAMA_SERVER_CTX_GUARD=1 ...

Scenario (sizes scale with --ctx, numbers below for 65536):
  A (slot 0) and B (slot 1): prompt 12000 tokens ending in a counting sequence, n_predict 10000, temperature 0.
  C (slot 2), once A and B generate: prompt 24000 + n_predict 500 -> must be refused with HTTP 400 at admission
    (44008 cells reserved by A and B, 21528 left).
  D (slot 3), right after: prompt 20000, no n_predict -> admitted (20004 <= 21528), generates until the shared context
    is full (A + B + D ~ 65536 when each of them has ~6000-7600 tokens) -> only D must end with the overflow error.
  A and B must keep generating after D ends and finish 10000 tokens with a correct counting sequence.
Text of each slot is appended to results/multislot/live_slotK.txt (append only)."""
import argparse, json, re, threading, time, urllib.error, urllib.request

CONTEXT_FILE = "$MODELS_DIR/qwen4/ctx1m/context.txt"
LIVE_DIR = "$MODELS_DIR/qwen4/results/multislot"
TAIL = "\n\nThe integers from 1 upward, separated by single spaces:\n1 2 3 4 5 6 7 8 9 10 11 12"


def post(port, path, body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def tokenize(port, text, special):
    return post(port, "/tokenize", {"content": text, "add_special": special, "parse_special": special})["tokens"]


def run_req(port, name, slot, ids, n_predict, rec, label):
    rec.update({"name": name, "slot": slot, "prompt_n": len(ids), "n_predict": n_predict, "chunks": [], "text": "",
                "error": None, "http": None, "finish": None, "tokens": None})
    body = {"prompt": ids, "temperature": 0.0, "id_slot": slot, "stream": True, "cache_prompt": False}
    if n_predict is not None:
        body["n_predict"] = n_predict
    live = open(f"{LIVE_DIR}/live_slot{slot}.txt", "a", encoding="utf-8")
    live.write(f"\n\n===== [{time.strftime('%H:%M:%S')}] {label} | ctx guard test | {name} | slot {slot} | prompt {len(ids)} "
               f"ids | n_predict {n_predict} =====\n")
    live.flush()
    rec["t_send"] = time.time()
    text = []
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json", "accept": "text/event-stream"})
        with urllib.request.urlopen(req, timeout=1800) as resp:
            rec["http"] = resp.status
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if line.startswith("error"):
                    rec["error"] = line[:400]
                    break
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                ch = json.loads(payload)
                if "error" in ch:
                    rec["error"] = json.dumps(ch["error"])[:400]
                    break
                c = ch.get("content") or ""
                if c:
                    rec["chunks"].append(time.time())
                    text.append(c)
                    live.write(c)
                    live.flush()
                if ch.get("stop"):
                    rec["finish"] = ch.get("stop_type")
                    rec["tokens"] = ch.get("tokens_predicted")
                    break
    except urllib.error.HTTPError as e:
        rec["http"] = e.code
        rec["error"] = e.read().decode("utf-8", errors="replace")[:400]
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"[:400]
    rec["t_end"] = time.time()
    rec["text"] = "".join(text)
    live.write(f"\n[{time.strftime('%H:%M:%S')}] end: finish={rec['finish']} tokens={rec['tokens']} http={rec['http']} "
               f"error={rec['error']}\n")
    live.close()


def counting_ok(text, first=13):
    nums = re.findall(r"\d+", text)
    if len(nums) < 2:
        return False, "no numbers"
    nums = nums[:-1]  # the last one may be cut by n_predict
    for i, s in enumerate(nums):
        if int(s) != first + i:
            return False, f"mismatch at index {i}: {s} != {first + i}"
    return True, f"{len(nums)} consecutive numbers {first}..{first + len(nums) - 1}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--server-pid", type=int, default=0)
    ap.add_argument("--label", default="ctxguard")
    args = ap.parse_args()
    s = args.ctx / 65536.0
    nA, npA, nC, npC, nD = int(12000 * s), int(10000 * s), int(24000 * s), 500, int(20000 * s)

    with open(CONTEXT_FILE, encoding="utf-8") as f:
        filler = f.read(int((nA + nA + nC + nD) * 3.5) + 20000)
    fill_ids = tokenize(args.port, filler, True)
    tail_ids = tokenize(args.port, TAIL, False)
    off = 0

    def prompt(n):
        nonlocal off
        body = fill_ids[off:off + n - len(tail_ids)]
        off += n
        assert len(body) == n - len(tail_ids), "filler too short"
        return body + tail_ids

    pA, pB, pC, pD = prompt(nA), prompt(nA), prompt(nC), prompt(nD)
    recs = {k: {} for k in "ABCD"}
    print(f"[{time.strftime('%T')}] ctx {args.ctx}: A,B {nA}+{npA}, C {nC}+{npC}, D {nD}+unbounded", flush=True)
    tA = threading.Thread(target=run_req, args=(args.port, "A", 0, pA, npA, recs["A"], args.label))
    tB = threading.Thread(target=run_req, args=(args.port, "B", 1, pB, npA, recs["B"], args.label))
    tA.start(); tB.start()
    t0 = time.time()
    while time.time() - t0 < 300:
        if len(recs["A"].get("chunks", [])) >= 200 and len(recs["B"].get("chunks", [])) >= 200:
            break
        if recs["A"].get("t_end") or recs["B"].get("t_end"):
            break
        time.sleep(0.2)
    print(f"[{time.strftime('%T')}] A and B generating ({len(recs['A'].get('chunks', []))}, {len(recs['B'].get('chunks', []))} chunks), sending C", flush=True)
    run_req(args.port, "C", 2, pC, npC, recs["C"], args.label)
    print(f"[{time.strftime('%T')}] C: http={recs['C']['http']} error={recs['C']['error']}", flush=True)
    tD = threading.Thread(target=run_req, args=(args.port, "D", 3, pD, None, recs["D"], args.label))
    tD.start()
    tD.join()
    print(f"[{time.strftime('%T')}] D ended: tokens chunks={len(recs['D']['chunks'])} finish={recs['D']['finish']} error={recs['D']['error']}", flush=True)
    tA.join(); tB.join()

    ok_all = True
    lines = []
    tDend = recs["D"]["t_end"]
    for k in "AB":
        r = recs[k]
        cok, cmsg = counting_ok(r["text"])
        after = sum(1 for t in r["chunks"] if t > tDend)
        good = r["error"] is None and r["tokens"] == npA and cok and after > 0
        ok_all &= good
        lines.append(f"{k}: {'OK' if good else 'FAIL'} finish={r['finish']} tokens={r['tokens']} error={r['error']} counting: {cmsg}, "
                     f"chunks after D ended {after}")
    rc = recs["C"]
    cgood = rc["http"] == 400 and "exceed_context_size_error" in (rc["error"] or "") and not rc["chunks"]
    ok_all &= cgood
    lines.append(f"C: {'OK' if cgood else 'FAIL'} http={rc['http']} chunks={len(rc['chunks'])} error={rc['error']}")
    rd = recs["D"]
    dgood = rd["error"] is not None and "Context size has been exceeded" in rd["error"] and len(rd["chunks"]) > 0
    ok_all &= dgood
    lines.append(f"D: {'OK' if dgood else 'FAIL'} generated chunks={len(rd['chunks'])} error={rd['error']}")
    with open(args.out, "w", encoding="utf-8") as f:
        for k in "ABCD":
            r = dict(recs[k]); r["n_chunks"] = len(r.pop("chunks")); r["text_tail"] = r.pop("text")[-300:]
            f.write(json.dumps(r) + "\n")
    print("\n== ctx guard test ==")
    for l in lines:
        print(l)
    print("RESULT", "PASS" if ok_all else "FAIL")
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
