#!/usr/bin/env python3
"""Multi-slot generation benchmark for the local llama.cpp server (threads + urllib only, JSON lines output).

For each N: N simultaneous requests (barrier), distinct id_slot 0..N-1, N different prompt slices of similar length.
Each prompt is first run alone once (md5 baseline, at temperature 0 the multi-slot run must match it).
While each N runs, per-GPU utilization/power (1 Hz, nvidia-smi) and the CPU use of the server main thread
(/proc/PID/task/PID/stat, 4 Hz) are sampled and reduced over the generation window of that N.

Usage: ms_bench.py OUT.jsonl --port 8081 --n 1,2,3,4 --npredict 600 --temp 0 [--prompt-file F] [--budget N]
                   [--endpoint completion|chat] [--label TEXT] [--server-pid PID] [--no-solo] [--marker FILE]
"""
import argparse, hashlib, json, os, subprocess, sys, threading, time, urllib.request

DEFAULT_PROMPT = "$MODELS_DIR/qwen4/prompts/prompt_20k.txt"
SUFFIX = "\n\nResumo:"
TICK = os.sysconf("SC_CLK_TCK")
TIMEOUT = 600
SAMPLES_GPU = []   # (t, gpu, util, power, mem_used)
SAMPLES_CPU = []   # (t, cpu_ticks)
STOP = threading.Event()


def now():
    return time.time()


def ts(t=None):
    return time.strftime("%H:%M:%S", time.localtime(t or now()))


# ---------------------------------------------------------------- samplers
def gpu_sampler():
    cmd = ["nvidia-smi", "--query-gpu=index,utilization.gpu,power.draw,memory.used", "--format=csv,noheader,nounits"]
    while not STOP.is_set():
        t0 = now()
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
            t = now()
            for line in out.strip().splitlines():
                p = [x.strip() for x in line.split(",")]
                SAMPLES_GPU.append((t, int(p[0]), float(p[1]), float(p[2]), float(p[3])))
        except Exception:  # noqa: BLE001
            pass
        STOP.wait(max(0.05, 1.0 - (now() - t0)))


def read_ticks(path):
    with open(path) as f:
        s = f.read()
    rest = s[s.rindex(")") + 2:].split()   # rest[0] is field 3 (state), utime is field 14, stime field 15
    return int(rest[11]) + int(rest[12])


def read_nvcsw(pid):
    with open(f"/proc/{pid}/task/{pid}/status") as f:
        for line in f:
            if line.startswith("nonvoluntary_ctxt_switches"):
                return int(line.split()[1])
    return 0


def read_cpu_busy(cpus=(14, 15)):
    """busy jiffies (all but idle and iowait) of the given logical CPUs from /proc/stat"""
    out = {}
    with open("/proc/stat") as f:
        for line in f:
            p = line.split()
            if p[0].startswith("cpu") and p[0][3:].isdigit() and int(p[0][3:]) in cpus:
                v = [int(x) for x in p[1:]]
                out[int(p[0][3:])] = sum(v) - v[3] - v[4]
    return out


def cpu_sampler(pid):
    # (t, main thread ticks, whole process ticks, main thread nonvoluntary switches, {cpu: busy jiffies})
    while not STOP.is_set():
        try:
            SAMPLES_CPU.append((now(), read_ticks(f"/proc/{pid}/task/{pid}/stat"), read_ticks(f"/proc/{pid}/stat"),
                                read_nvcsw(pid), read_cpu_busy()))
        except Exception:  # noqa: BLE001
            pass
        STOP.wait(0.25)


def gpu_stats(w0, w1):
    out = {}
    for g in sorted({s[1] for s in SAMPLES_GPU}):
        v = [s for s in SAMPLES_GPU if s[1] == g and w0 <= s[0] <= w1]
        if v:
            out[g] = {"util": round(sum(s[2] for s in v) / len(v), 1), "power": round(sum(s[3] for s in v) / len(v), 1),
                      "mem_max": max(s[4] for s in v), "n": len(v)}
        else:
            out[g] = {"util": None, "power": None, "mem_max": None, "n": 0}
    return out


def cpu_stat(w0, w1):
    """main thread %, whole process %, main thread nonvoluntary switches/s, CPU14 busy %, CPU15 busy %"""
    v = [s for s in SAMPLES_CPU if w0 <= s[0] <= w1]
    if len(v) < 2 or v[-1][0] <= v[0][0]:
        return None
    dt = v[-1][0] - v[0][0]
    out = {"main": round(100.0 * (v[-1][1] - v[0][1]) / TICK / dt, 1),
           "proc": round(100.0 * (v[-1][2] - v[0][2]) / TICK / dt, 1),
           "nvcsw_s": round((v[-1][3] - v[0][3]) / dt, 1)}
    for c in (14, 15):
        if c in v[0][4] and c in v[-1][4]:
            out[f"cpu{c}"] = round(100.0 * (v[-1][4][c] - v[0][4][c]) / TICK / dt, 1)
    return out


# ---------------------------------------------------------------- prompts and requests
def make_prompts(path, count, nchars):
    text = open(path, encoding="utf-8", errors="replace").read()
    nchars = min(nchars, len(text))
    span = max(len(text) - nchars, 0)
    offs = [k * span // max(count - 1, 1) for k in range(count)]
    return [text[o:o + nchars] + SUFFIX for o in offs], offs


def build(args, prompt, slot):
    if args.endpoint == "chat":
        body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": args.npredict, "temperature": args.temp,
                "seed": args.seed, "cache_prompt": False, "id_slot": slot, "stream": False}
        if args.budget:
            body["reasoning_budget_tokens"] = args.budget
        path = "/v1/chat/completions"
    else:
        body = {"prompt": prompt, "n_predict": args.npredict, "temperature": args.temp, "seed": args.seed,
                "cache_prompt": False, "id_slot": slot, "stream": False}
        path = "/completion"
    if args.ignore_eos:
        body["ignore_eos"] = True
    return path, body


def post(args, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}{path}", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=TIMEOUT))


def one_request(args, k, slot, prompt, t_ref, barrier=None):
    """Runs one request (after the barrier if given), returns the per-request record."""
    r = {"type": "request", "prompt": k, "slot_req": slot, "ok": False}
    path, body = build(args, prompt, slot)
    if barrier is not None:
        try:
            barrier.wait(timeout=60)
        except threading.BrokenBarrierError:
            r["error"] = "barrier broken"
            return r
    t_send = now()
    try:
        resp = post(args, path, body)
        r["t_end"] = now()
        tm = resp.get("timings") or {}
        if args.endpoint == "chat":
            msg = (resp.get("choices") or [{}])[0].get("message", {})
            content = (msg.get("reasoning_content") or "") + "\x00" + (msg.get("content") or "")
            r["finish"] = (resp.get("choices") or [{}])[0].get("finish_reason")
            r["tokens"] = (resp.get("usage") or {}).get("completion_tokens", tm.get("predicted_n"))
        else:
            content = resp.get("content") or ""
            r["finish"] = resp.get("stop_type")
            r["tokens"] = resp.get("tokens_predicted", tm.get("predicted_n"))
        r["md5"] = hashlib.md5(content.encode("utf-8")).hexdigest()
        r["head"] = content[:60].replace("\n", " ")
        if args.save_text:
            r["text"] = content
        r["slot"] = resp.get("id_slot", slot)
        r["tps"] = tm.get("predicted_per_second")
        r["pps"] = tm.get("prompt_per_second")
        r["predicted_ms"] = tm.get("predicted_ms")
        r["prompt_ms"] = tm.get("prompt_ms")
        r["prompt_n"] = tm.get("prompt_n")
        r["draft_n"] = tm.get("draft_n")
        r["draft_n_accepted"] = tm.get("draft_n_accepted")
        r["t_send_off"] = round(t_send - t_ref, 4)
        r["wall"] = round(r["t_end"] - t_ref, 3)
        r["ok"] = r["tokens"] is not None
        if not r["ok"]:
            r["error"] = "no token count in response: " + str(list(resp.keys()))[:150]
    except Exception as e:  # noqa: BLE001
        r["t_end"] = now()
        r["error"] = repr(e)[:200]
        r["wall"] = round(r["t_end"] - t_ref, 3)
    return r


def run_group(args, prompts, n, label_n):
    """N simultaneous requests with the prompts 0..n-1 on slots 0..n-1. Returns (records, t0)."""
    t_ref = [0.0]
    recs = [None] * n

    def act():
        t_ref[0] = now()
        if args.marker:
            try:
                with open(args.marker, "w") as f:
                    f.write(f"{t_ref[0]}\n")
            except OSError:
                pass

    barrier = threading.Barrier(n, action=act)

    def worker(k):
        # t_ref is read after the barrier has set it
        recs[k] = one_request_wrapper(k)

    def one_request_wrapper(k):
        try:
            barrier.wait(timeout=60)
        except threading.BrokenBarrierError:
            return {"type": "request", "prompt": k, "slot_req": k, "ok": False, "error": "barrier broken"}
        return one_request(args, k, k, prompts[k], t_ref[0], None)

    th = [threading.Thread(target=worker, args=(k,), daemon=True) for k in range(n)]
    for t in th:
        t.start()
    for t in th:
        t.join(TIMEOUT + 90)
    recs = [r if r is not None else {"type": "request", "ok": False, "error": "thread did not finish"} for r in recs]
    return recs, t_ref[0]


# ---------------------------------------------------------------- main
def fmt(x, d=1):
    return "-" if x is None else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--n", default="1,2,3,4")
    ap.add_argument("--npredict", type=int, default=600)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--prompt-file", default=DEFAULT_PROMPT)
    ap.add_argument("--slice-chars", type=int, default=6000)
    ap.add_argument("--budget", type=int, default=0, help="reasoning_budget_tokens (chat endpoint only)")
    ap.add_argument("--endpoint", choices=["completion", "chat"], default="completion")
    ap.add_argument("--label", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--server-pid", type=int, default=0)
    ap.add_argument("--no-solo", action="store_true", help="skip the alone-run md5 baseline (profiling use)")
    ap.add_argument("--ignore-eos", action="store_true",
                    help="force exactly n_predict tokens. WARNING: adds a logit bias, which turns off the top-64 candidate "
                         "path (common_sampler_candidates_need returns 0) and samples the whole vocabulary on the CPU")
    ap.add_argument("--save-text", action="store_true", help="keep the full response text in the JSONL (divergence check)")
    ap.add_argument("--marker", default="", help="file written when the first group is released (for ms_prof.sh)")
    args = ap.parse_args()
    if args.budget and args.endpoint != "chat":
        print("ERROR: --budget needs --endpoint chat", file=sys.stderr)
        return 2
    ns = [int(x) for x in args.n.split(",") if x]
    maxn = max(ns)
    prompts, offs = make_prompts(args.prompt_file, maxn, args.slice_chars)

    fout = open(args.out, "a", encoding="utf-8")

    def emit(obj):
        fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        fout.flush()

    emit({"type": "header", "label": args.label, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args),
          "offsets": offs, "prompt_chars": [len(p) for p in prompts]})
    print(f"[{ts()}] START label={args.label!r} endpoint={args.endpoint} n={ns} npredict={args.npredict} temp={args.temp} "
          f"budget={args.budget} slices@{offs} server_pid={args.server_pid or '-'}", flush=True)

    th = [threading.Thread(target=gpu_sampler, daemon=True)]
    if args.server_pid:
        th.append(threading.Thread(target=cpu_sampler, args=(args.server_pid,), daemon=True))
    for t in th:
        t.start()

    # solo baselines
    base = {}
    if not args.no_solo:
        for k in range(maxn):
            p0 = now()
            r = one_request(args, k, 0, prompts[k], p0)
            r.update({"type": "solo", "n": 1})
            emit(r)
            if r["ok"]:
                base[k] = r["md5"]
            print(f"[{ts()}] solo prompt {k}: {'ok' if r['ok'] else 'ERROR ' + r.get('error', '')} tokens={r.get('tokens')} "
                  f"tps={fmt(r.get('tps'))} md5={r.get('md5', '-')[:8]} wall={r['wall']}s", flush=True)

    rows = []
    for n in ns:
        recs, t0 = run_group(args, prompts, n, n)
        ok = [r for r in recs if r.get("ok")]
        for r in recs:
            r["n"] = n
            if r.get("ok"):
                b = base.get(r["prompt"])
                r["match"] = "NOBASE" if b is None else ("MATCH" if b == r["md5"] else "DIFFERENT")
            emit(r)
        print(f"[{ts()}] N={n} done: {len(ok)}/{n} ok", flush=True)
        for r in recs:
            if r.get("ok"):
                print(f"    prompt {r['prompt']} slot {r.get('slot')} tokens={r['tokens']} tps={fmt(r['tps'])} pps={fmt(r['pps'], 0)} "
                      f"draft {r['draft_n_accepted']}/{r['draft_n']} wall={r['wall']}s md5={r['md5'][:8]} {r['match']}", flush=True)
            else:
                print(f"    prompt {r.get('prompt')} ERROR {r.get('error')}", flush=True)
        s = {"type": "summary", "n": n, "ok": len(ok), "label": args.label}
        if ok:
            tot = sum(r["tokens"] for r in ok)
            t_end = max(r["t_end"] for r in ok)
            gstart = [r["t_end"] - (r["predicted_ms"] or 0) / 1000 for r in ok]
            s["tokens"] = tot
            s["agg_wall_tps"] = round(tot / (t_end - t0), 1)
            s["agg_gen_tps"] = round(tot / max(t_end - min(gstart), 1e-3), 1)
            s["sum_server_tps"] = round(sum(r["tps"] or 0 for r in ok), 1)
            s["mean_req_tps"] = round(sum(r["tps"] or 0 for r in ok) / len(ok), 1)
            dn = sum(r["draft_n"] or 0 for r in ok)
            s["accept"] = round(sum(r["draft_n_accepted"] or 0 for r in ok) / dn, 3) if dn else None
            # one draft per generation step and slot (n_max 1): step time = predicted_ms / draft_n, without MTP / tokens
            st = [(r["predicted_ms"] or 0) / (r["draft_n"] or r["tokens"] or 1) for r in ok]
            s["step_ms"] = round(sum(st) / len(st), 2)
            w0, w1 = max(gstart), min(r["t_end"] for r in ok)
            s["window"] = "overlap"
            if w1 - w0 < 3.0:
                w0, w1, s["window"] = min(gstart), t_end, "full"
            s["window_s"] = round(w1 - w0, 1)
            s["gpu"] = gpu_stats(w0, w1)
            s["cpu_main_pct"] = cpu_stat(w0, w1) if args.server_pid else None
            ms = [r["match"] for r in ok]
            s["match"] = f"{ms.count('MATCH')}/{len(ms)}" + (f" DIFF={ms.count('DIFFERENT')}" if "DIFFERENT" in ms else "") \
                + (f" NOBASE={ms.count('NOBASE')}" if "NOBASE" in ms else "")
        emit(s)
        rows.append(s)
        time.sleep(2)

    STOP.set()
    print(f"\n== {args.label} endpoint={args.endpoint} npredict={args.npredict} temp={args.temp} budget={args.budget} ==")
    print("N  agg_wall  agg_gen  sum_srv  mean/req  step_ms  accept  match         win(s)  GPU util%/W per GPU             "
          "CPU% main/proc/cpu14/cpu15  nvcsw/s")
    for s in rows:
        if "agg_wall_tps" not in s:
            print(f"{s['n']}  no successful request")
            continue
        g = "  ".join(f"g{i}:{fmt(v['util'], 0)}%/{fmt(v['power'], 0)}W" for i, v in s["gpu"].items())
        c = s["cpu_main_pct"] or {}
        cs = "/".join(fmt(c.get(k)) for k in ("main", "proc", "cpu14", "cpu15"))
        print(f"{s['n']}  {s['agg_wall_tps']:8.1f}  {s['agg_gen_tps']:7.1f}  {s['sum_server_tps']:7.1f}  {s['mean_req_tps']:8.1f}  "
              f"{s['step_ms']:7.2f}  {fmt(s['accept'], 3):>6}  {s['match']:<12}  {s['window_s']:5.1f}{s['window'][0]}  {g:<30}  "
              f"{cs:<26}  {fmt(c.get('nvcsw_s'))}")
    errs = sum(1 for s in rows if s.get("ok", 0) < s["n"])
    print(f"[{ts()}] DONE groups_with_errors={errs} out={args.out}", flush=True)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
