#!/usr/bin/env python3
"""F1.4 scenario: three agents warm at ~240K tokens each generate continuously, then a fourth agent arrives with a
~240K-token prompt. Measures how the generating agents fare during the newcomer's prefill and how fast that prefill is.

Phases (temperature 0, /completion, stream, slots 0..3, the four quarters of ctx1m/context.txt as in ms_full N=4):
  W. warm: slots 0, 1, 2 one after the other, quarter k + Q2, cache_prompt true, n_predict 1 (not measured)
  G. slots 0, 1, 2 send the same prompt again as token ids (tokenized before), cache_prompt true, --gen-npredict tokens,
     staggered by --stagger s (0.02: the same order every run)
  A. when slot 0 has streamed --arrive-after chunks, slot 3 sends quarter 3 + Q1 as token ids (tokenized before),
     cache_prompt false, --arrive-npredict tokens
Metrics: tok/s of each generating agent before (the --pre-window s before the arrival), during (arrival -> first
token of slot 3) and after (first token of slot 3 -> +--post-window s); the longest gap between two chunks of a
generating agent during the prefill; slot 3 prompt tok/s (server) and time to first token; utilization and watts per
GPU during the prefill window; VRAM peak. Live text in results/multislot/live_slot0..3.txt (append only).

Usage (through ms_full_run.sh with CLIENT=this file, N=4): ms_arrive.py OUT.jsonl --port 8081 --n 4 [--server-pid PID]
       [--label L] [--gen-npredict 5000] [--arrive-after 600] [--arrive-npredict 200] [--save-text]
"""
import argparse, copy, json, os, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ms_full as M  # noqa: E402


def chunk_rate(ch, w0, w1):
    n = sum(1 for c in ch if w0 <= c <= w1)
    return round(n / (w1 - w0), 2) if w1 > w0 else None


def max_gap(ch, w0, w1):
    v = [w0] + [c for c in ch if w0 <= c <= w1] + [w1]
    return round(max(b - a for a, b in zip(v, v[1:])), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--n", type=int, default=4, choices=[4])
    ap.add_argument("--ctx", type=int, default=1048576)
    ap.add_argument("--total", type=int, default=977000)
    ap.add_argument("--chars-per-token", type=float, default=M.CHARS_PER_TOKEN)
    ap.add_argument("--context-file", default=M.CONTEXT_FILE)
    ap.add_argument("--server-pid", type=int, default=0)
    ap.add_argument("--label", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-text", action="store_true")
    ap.add_argument("--gen-npredict", type=int, default=5000)
    ap.add_argument("--arrive-after", type=int, default=600, help="slot 3 is sent when slot 0 has streamed this many chunks")
    ap.add_argument("--arrive-npredict", type=int, default=200)
    ap.add_argument("--stagger", type=float, default=0.02)
    ap.add_argument("--pre-window", type=float, default=4.0)
    ap.add_argument("--post-window", type=float, default=5.0)
    args = ap.parse_args()
    # fields stream_request reads
    args.chat_budget = None
    args.progress = False
    args.npredict = 1
    args.npredict2 = args.gen_npredict

    prompts, offs, note = M.make_prompts(args.context_file, 4, args.total, args.chars_per_token)
    pg = [p + M.Q2 for p in prompts[:3]]
    pa = prompts[3] + M.Q1
    fout = open(args.out, "a", encoding="utf-8")

    def emit(obj):
        fout.write(json.dumps({k: v for k, v in obj.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
        fout.flush()

    emit({"type": "header", "label": args.label, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args),
          "offsets": offs, "note": note, "scenario": "F1.4 arrive"})
    print(f"[{M.ts()}] START arrive label={args.label!r} gen_npredict={args.gen_npredict} arrive_after={args.arrive_after}", flush=True)
    gcsv = args.out[:-6] + ".gpu.csv" if args.out.endswith(".jsonl") else args.out + ".gpu.csv"
    th = [threading.Thread(target=M.gpu_sampler, args=(gcsv,), daemon=True), threading.Thread(target=M.heartbeat, daemon=True)]
    if args.server_pid:
        th.append(threading.Thread(target=M.cpu_sampler, args=(args.server_pid,), daemon=True))
    for t in th:
        t.start()
    time.sleep(3)

    bad = 0
    # W: warm, one slot after the other (deterministic history)
    t_w = M.now()
    for k in range(3):
        a = copy.copy(args); a.npredict = 1
        r = M.stream_request(a, k, pg[k], {"cache_prompt": True}, t_w, 1)
        emit({**r, "phase": "warm"})
        print(f"[{M.ts()}] warm slot {k}: ok={r.get('ok')} prompt_n={r.get('prompt_n')} pps={M.fmt(r.get('pps'), 0)} err={r.get('error')}", flush=True)
        bad += 0 if r.get("ok") else 1
    if bad:
        M.STOP.set(); return 1
    ids_g = [M.tokenize(args, p) for p in pg]
    ids_a = M.tokenize(args, pa)
    print(f"[{M.ts()}] tokenized: gen {[len(x) for x in ids_g]} arrive {len(ids_a)}", flush=True)
    time.sleep(2)

    recs = [None] * 4
    t_ref = M.now()
    arrive = {}

    def gen_worker(k):
        time.sleep(k * args.stagger)
        recs[k] = M.stream_request(args, k, ids_g[k], {"cache_prompt": True}, t_ref, 2, pg[k])

    def arrive_worker():
        st = M.STATE
        t0 = M.now()
        while True:
            c = st.get("2.0", {}).get("chunks", 0)
            if c >= args.arrive_after:
                break
            if st.get("2.0", {}).get("phase") in ("done", "ERR") or M.now() - t0 > 900:
                arrive["error"] = "slot 0 ended or timed out before the arrival point"
                return
            time.sleep(0.001)
        a = copy.copy(args); a.npredict = args.arrive_npredict
        arrive["t"] = M.now()
        arrive["slot0_chunks"] = st.get("2.0", {}).get("chunks", 0)
        recs[3] = M.stream_request(a, 3, ids_a, {"cache_prompt": False}, t_ref, 3, pa)

    ths = [threading.Thread(target=gen_worker, args=(k,), daemon=True) for k in range(3)]
    ths.append(threading.Thread(target=arrive_worker, daemon=True))
    print(f"[{M.ts()}] G: releasing 3 generating agents, slot 3 after {args.arrive_after} chunks of slot 0", flush=True)
    for t in ths:
        t.start()
    for t in ths:
        t.join(M.TIMEOUT + 120)
    time.sleep(2)
    M.STOP.set()

    recs = [r if r is not None else {"ok": False, "error": arrive.get("error", "no record"), "_chunks": []} for r in recs]
    for r in recs:
        emit(r)
    bad = sum(1 for r in recs if not r.get("ok"))
    if bad or "t" not in arrive:
        print(f"[{M.ts()}] ERRORS: {[r.get('error') for r in recs]} {arrive}", flush=True)
        return 1
    ta = arrive["t"]
    tf = recs[3]["t_first"]
    s = {"type": "summary", "label": args.label, "arrive_off_s": round(ta - t_ref, 3), "slot0_chunks_at_arrival": arrive["slot0_chunks"],
         "arrive_prompt_n": recs[3]["prompt_n"], "arrive_pps_server": recs[3]["pps"], "arrive_prompt_ms": recs[3]["prompt_ms"],
         "arrive_ttft_s": round(tf - ta, 3), "prefill_window_s": round(tf - ta, 3)}
    s["arrive_pps_wall"] = round(recs[3]["prompt_n"] / (tf - ta), 1)
    per = []
    for k in range(3):
        ch = recs[k]["_chunks"]
        t_end = recs[k]["t_end"]
        post1 = min(tf + args.post_window, t_end)
        per.append({"slot": k, "before": chunk_rate(ch, ta - args.pre_window, ta), "during": chunk_rate(ch, ta, tf),
                    "after": chunk_rate(ch, tf, post1), "max_gap_during_s": max_gap(ch, ta, tf),
                    "tokens": recs[k]["tokens"], "md5": recs[k]["md5"], "finish": recs[k].get("finish"),
                    "ended_before_prefill_end": t_end < tf})
    s["gen"] = per
    s["gen_during_mean"] = round(sum(p["during"] for p in per) / 3, 2)
    s["gen_during_min"] = min(p["during"] for p in per)
    s["max_gap_during_s"] = max(p["max_gap_during_s"] for p in per)
    s["gpu_before"] = M.gpu_stats(ta - args.pre_window, ta)
    s["gpu_prefill"] = M.gpu_stats(ta, tf)
    s["gpu_after"] = M.gpu_stats(tf, tf + args.post_window)
    s["cpu_prefill"] = M.cpu_stat(ta, tf) if args.server_pid else None
    s["md5_arrive"] = recs[3]["md5"]
    peak = {}
    for smp in M.SAMPLES_GPU:
        peak[smp[1]] = max(peak.get(smp[1], 0), smp[4])
    s["vram_peak"] = peak
    s["rss_peak_gib"] = round(M.RSS["max_kb"] / 1048576, 2) if args.server_pid else None
    emit(s)

    def g(d):
        return "  ".join(f"g{i}:{M.fmt(v['util'], 0)}%/{M.fmt(v['power'], 0)}W/{M.fmt(v['mem_max'], 0)}MiB" for i, v in d.items())
    print(f"\n== arrive {args.label} ==")
    print(f"slot 3 arrives at +{s['arrive_off_s']} s (slot 0 at {arrive['slot0_chunks']} chunks): prompt_n {s['arrive_prompt_n']}, "
          f"server pps {M.fmt(s['arrive_pps_server'], 0)}, wall pps {M.fmt(s['arrive_pps_wall'], 0)}, TTFT {s['arrive_ttft_s']} s, md5 {s['md5_arrive'][:8]}")
    for p in per:
        print(f"  gen slot {p['slot']}: before {M.fmt(p['before'])}  DURING {M.fmt(p['during'])}  after {M.fmt(p['after'])} tok/s  "
              f"max gap during {p['max_gap_during_s']} s  tokens {p['tokens']} md5 {p['md5'][:8]}{'  ENDED EARLY' if p['ended_before_prefill_end'] else ''}")
    print(f"  GPU before  {g(s['gpu_before'])}")
    print(f"  GPU prefill {g(s['gpu_prefill'])}  CPU main/proc {(s['cpu_prefill'] or {}).get('main')}/{(s['cpu_prefill'] or {}).get('proc')}%")
    print(f"  GPU after   {g(s['gpu_after'])}")
    print("VRAM peak over the whole run: " + " ".join(f"g{i}:{v:.0f}MiB" for i, v in sorted(peak.items())))
    if args.server_pid:
        print(f"server RSS peak: {s['rss_peak_gib']} GiB")
    print(f"[{M.ts()}] DONE errors=0 out={args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
