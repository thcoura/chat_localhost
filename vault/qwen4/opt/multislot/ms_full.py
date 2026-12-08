#!/usr/bin/env python3
"""Multi-agent benchmark at FULL context on the local llama.cpp server (threads + urllib only, JSON lines output).

One N per invocation (N = 1, 2, 4 ...): N different prompts, non-overlapping slices of the 1M context file, that together
fill about --total tokens, submitted at the same time on slots 0..N-1 (/completion, stream, cache_prompt false).
  A. prefill: per request server timings, aggregate rate = total prompt tokens / (release -> last first token).
  B. generation at full context: --npredict tokens each, aggregate tok/s over the window where all N generate.
  C. (--round2) same prompts + a different short suffix, cache_prompt true, same slots: generation with warm slots.
GPU (nvidia-smi, 1 Hz, whole run) goes to OUT.gpu.csv; summaries per window. CPU of the server main thread at 4 Hz
(needs --server-pid).

Usage: ms_full.py OUT.jsonl --port 8081 --n 1|2|4 [--total 977000] [--npredict 600] [--round2] [--server-pid PID]
                   [--label TEXT] [--save-text] [--chars-per-token 3.36] [--ctx 1048576] [--context-file F]
"""
import argparse, hashlib, json, os, subprocess, sys, threading, time, urllib.request

CONTEXT_FILE = "$MODELS_DIR/qwen4/ctx1m/context.txt"
# pp977.sh sends the whole context.txt: 3283477 characters -> prompt_n 977307 (results/pp977.txt): 3.3598 chars per token
CHARS_PER_TOKEN = 3.36
Q1 = "\n\nPergunta: resuma em uma frase o assunto principal do texto acima.\nResposta:"
# round 2 asks for a long answer: the generation window with all N slots busy must not end early at an EOS
Q2 = ("\n\nPergunta: liste, uma por uma e em detalhe, as funções, estruturas e seções que aparecem no texto acima, "
      "dizendo o que cada uma faz.\nResposta:")
TIMEOUT = 3600
TICK = os.sysconf("SC_CLK_TCK")
SAMPLES_GPU = []   # (t, gpu, util, power, mem_used)
SAMPLES_CPU = []   # (t, main ticks, proc ticks, main nonvoluntary switches, {cpu: busy jiffies})
STOP = threading.Event()
STATE = {}         # live state for the heartbeat: k -> dict


LIVE_DIR = "$MODELS_DIR/qwen4/results/multislot"


def now():
    return time.time()


def ts(t=None):
    return time.strftime("%H:%M:%S", time.localtime(t or now()))


def fmt(x, d=1):
    return "-" if x is None else f"{x:.{d}f}"


# ---------------------------------------------------------------- samplers
def gpu_sampler(csv_path):
    cmd = ["nvidia-smi", "--query-gpu=index,utilization.gpu,power.draw,memory.used", "--format=csv,noheader,nounits"]
    try:
        f = open(csv_path, "w")
    except OSError as e:
        print(f"WARNING: cannot write {csv_path}: {e}", flush=True)
        f = open(os.devnull, "w")
    with f:
        f.write("epoch,time,gpu,util_pct,power_w,mem_mib\n")
        while not STOP.is_set():
            t0 = now()
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
                t = now()
                for line in out.strip().splitlines():
                    p = [x.strip() for x in line.split(",")]
                    s = (t, int(p[0]), float(p[1]), float(p[2]), float(p[3]))
                    SAMPLES_GPU.append(s)
                    f.write(f"{t:.2f},{ts(t)},{s[1]},{s[2]:g},{s[3]:g},{s[4]:g}\n")
                f.flush()
            except Exception:  # noqa: BLE001
                pass
            STOP.wait(max(0.05, 1.0 - (now() - t0)))


def read_ticks(path):
    with open(path) as f:
        s = f.read()
    rest = s[s.rindex(")") + 2:].split()
    return int(rest[11]) + int(rest[12])


def read_nvcsw(pid):
    with open(f"/proc/{pid}/task/{pid}/status") as f:
        for line in f:
            if line.startswith("nonvoluntary_ctxt_switches"):
                return int(line.split()[1])
    return 0


def read_cpu_busy(cpus=(14, 15)):
    out = {}
    with open("/proc/stat") as f:
        for line in f:
            p = line.split()
            if p[0].startswith("cpu") and p[0][3:].isdigit() and int(p[0][3:]) in cpus:
                v = [int(x) for x in p[1:]]
                out[int(p[0][3:])] = sum(v) - v[3] - v[4]
    return out


RSS = {"max_kb": 0}


def cpu_sampler(pid):
    while not STOP.is_set():
        try:
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        RSS["max_kb"] = max(RSS["max_kb"], int(line.split()[1]))
        except Exception:  # noqa: BLE001
            pass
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
                      "power_max": max(s[3] for s in v), "mem_max": max(s[4] for s in v), "n": len(v)}
        else:
            out[g] = {"util": None, "power": None, "power_max": None, "mem_max": None, "n": 0}
    return out


def cpu_stat(w0, w1):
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


def heartbeat():
    """one line every 30 s: the run log must grow during the long prefill (the watchdog reads its mtime)"""
    while not STOP.wait(30):
        parts = []
        for k, s in sorted(STATE.items()):
            parts.append(f"r{k}:{s.get('phase')} chunks={s.get('chunks', 0)} prog={s.get('progress', '-')}")
        g = {}
        for s in SAMPLES_GPU[-8:]:
            g[s[1]] = f"{s[2]:.0f}%/{s[3]:.0f}W/{s[4]:.0f}MiB"
        print(f"[{ts()}] hb {' | '.join(parts)} | gpu " + " ".join(f"g{i}:{v}" for i, v in sorted(g.items())), flush=True)


# ---------------------------------------------------------------- prompts and requests
def make_prompts(path, n, total, cpt):
    text = open(path, encoding="utf-8", errors="replace").read()
    part = len(text) // n
    want = int(total * cpt / n)
    per = min(want, part)
    note = "" if per == want else f"WARNING: the file only gives {part} chars per prompt, wanted {want}: total will be ~{int(per * n / cpt)} tokens"
    offs = [k * part for k in range(n)]
    return [text[o:o + per] for o in offs], offs, note


def stream_request(args, k, prompt, body_extra, t_ref, rnd, live_text=None):
    """One streaming /completion request. Returns the record. Chunk timestamps kept in r['_chunks'] (not written)."""
    r = {"type": "request", "round": rnd, "prompt": k, "slot_req": k, "ok": False, "_chunks": []}
    body = {"prompt": prompt, "n_predict": args.npredict2 if rnd == 2 else args.npredict, "temperature": 0.0, "seed": args.seed, "id_slot": k,
            "stream": True}
    path = "/completion"
    if args.chat_budget is not None:
        # chat endpoint (step 6): same text as the user message, reasoning budget when > 0
        body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": body["n_predict"], "temperature": 0.0,
                "seed": args.seed, "id_slot": k, "stream": True}
        if args.chat_budget > 0:
            body["reasoning_budget_tokens"] = args.chat_budget
        path = "/v1/chat/completions"
    if args.progress:
        body["return_progress"] = True
    body.update(body_extra)
    st = STATE.setdefault(f"{rnd}.{k}", {})
    st.update({"phase": "sent", "chunks": 0})
    t_send = now()
    r["t_send"] = t_send
    text = []
    final = {}
    last_tm = {}
    # live text of this slot, for `tail -f` (fixed path, append only)
    live = open(f"{LIVE_DIR}/live_slot{k}.txt", "a", encoding="utf-8")
    lt = live_text if live_text is not None else prompt
    live.write(f"\n\n===== [{time.strftime('%H:%M:%S')}] {args.label or 'ms_full'} | rodada {rnd} | slot {k} | "
               f"prompt de {len(lt)} caracteres{' (enviado como ids)' if live_text is not None else ''} | fim do prompt: ...{lt[-200:]!r} =====\n"
               f"[prefill em curso, o texto aparece quando o modelo começar a gerar]\n")
    live.flush()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{args.port}{path}", data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json", "accept": "text/event-stream"})
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    if line.startswith("error"):
                        r["error"] = line[:200]
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ch = json.loads(payload)
                except ValueError:
                    r["error"] = "bad json chunk: " + payload[:100]
                    continue
                if "error" in ch:
                    r["error"] = json.dumps(ch["error"])[:200]
                    break
                t = now()
                if "prompt_progress" in ch and not ch.get("content"):
                    pp = ch["prompt_progress"]
                    st["progress"] = f"{pp.get('processed', '?')}/{pp.get('total', '?')}"
                    continue
                if path != "/completion":
                    chs = ch.get("choices") or [{}]
                    dl = chs[0].get("delta") or {}
                    c = (dl.get("reasoning_content") or "") + (dl.get("content") or "")
                    if chs[0].get("finish_reason"):
                        ch["stop"] = True
                        ch["stop_type"] = chs[0]["finish_reason"]
                        ch.setdefault("tokens_predicted", (ch.get("usage") or {}).get("completion_tokens"))
                else:
                    c = ch.get("content") or ""
                if c:
                    if "t_first" not in r:
                        r["t_first"] = t
                        st["phase"] = "gen"
                    r["_chunks"].append(t)
                    st["chunks"] = len(r["_chunks"])
                    text.append(c)
                    if len(r["_chunks"]) == 1:
                        live.write(f"[{time.strftime('%H:%M:%S')}] primeiro token depois de {t - t_send:.1f} s\n")
                    live.write(c)
                    live.flush()
                if ch.get("timings"):
                    last_tm["t"] = ch["timings"]
                if ch.get("usage"):
                    last_tm["usage"] = ch["usage"]
                if ch.get("stop"):
                    final = ch
                    if path == "/completion" or ch.get("timings"):
                        break
        r["t_end"] = now()
        content = "".join(text)
        tm = final.get("timings") or last_tm.get("t") or {}
        if final.get("tokens_predicted") is None and last_tm.get("usage"):
            final["tokens_predicted"] = last_tm["usage"].get("completion_tokens")
        r["has_timings"] = bool(tm)
        r["finish"] = final.get("stop_type")
        r["tokens"] = final.get("tokens_predicted", tm.get("predicted_n"))
        r["chunks"] = len(r["_chunks"])
        if r["tokens"] is None:
            r["tokens"] = r["chunks"]
        r["md5"] = hashlib.md5(content.encode("utf-8")).hexdigest()
        r["head"] = content[:60].replace("\n", " ")
        if args.save_text:
            r["text"] = content
        r["slot"] = final.get("id_slot", k)
        for key, src in (("tps", "predicted_per_second"), ("pps", "prompt_per_second"), ("predicted_ms", "predicted_ms"),
                         ("prompt_ms", "prompt_ms"), ("prompt_n", "prompt_n"), ("cache_n", "cache_n"),
                         ("draft_n", "draft_n"), ("draft_n_accepted", "draft_n_accepted")):
            r[key] = tm.get(src)
        r["tokens_evaluated"] = final.get("tokens_evaluated")
        r["tokens_cached"] = final.get("tokens_cached")
        r["t_send_off"] = round(t_send - t_ref, 4)
        r["ttft"] = round(r["t_first"] - t_ref, 3) if "t_first" in r else None
        r["wall"] = round(r["t_end"] - t_ref, 3)
        r["ok"] = "t_first" in r and not r.get("error") and bool(final)
        if not r["ok"] and "error" not in r:
            r["error"] = "stream ended without stop chunk or without content" + ("" if final else " (no final chunk)")
    except Exception as e:  # noqa: BLE001
        r["t_end"] = now()
        r["error"] = repr(e)[:200]
        r["wall"] = round(r["t_end"] - t_ref, 3)
        r["chunks"] = len(r["_chunks"])
    st["phase"] = "done" if r["ok"] else "ERR"
    live.write(f"\n===== [{time.strftime('%H:%M:%S')}] fim: {len(r['_chunks'])} trechos em {r['t_end'] - t_send:.1f} s"
               f"{'' if r['ok'] else ', ERRO: ' + str(r.get('error'))} =====\n")
    live.close()
    return r


def tokenize(args, text):
    """ids of a prompt as /completion tokenizes it (special tokens added and parsed)"""
    body = {"content": text, "add_special": True, "parse_special": True}
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/tokenize", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp)["tokens"]


def run_round(args, prompts, rnd, extra, label, texts=None):
    """N simultaneous requests (barrier). Returns (records, t0)."""
    n = len(prompts)
    t_ref = [0.0]
    recs = [None] * n

    def act():
        t_ref[0] = now()

    barrier = threading.Barrier(n, action=act)

    def worker(k):
        try:
            barrier.wait(timeout=120)
        except threading.BrokenBarrierError:
            recs[k] = {"type": "request", "round": rnd, "prompt": k, "ok": False, "error": "barrier broken", "_chunks": []}
            return
        stg = args.stagger1 if rnd == 1 else args.stagger2
        if stg > 0:
            # fixed arrival order (slot 0 first): the server launches tasks in arrival order and the first one gets
            # the first batches alone, so a racy order changes the batch history and with it the temperature-0 text
            time.sleep(k * stg)
        recs[k] = stream_request(args, k, prompts[k], extra, t_ref[0], rnd, None if texts is None else texts[k])

    th = [threading.Thread(target=worker, args=(k,), daemon=True) for k in range(n)]
    print(f"[{ts()}] {label}: releasing {n} request(s)", flush=True)
    for t in th:
        t.start()
    for t in th:
        t.join(TIMEOUT + 120)
    recs = [r if r is not None else {"type": "request", "round": rnd, "ok": False, "error": "thread did not finish",
                                      "_chunks": []} for r in recs]
    return recs, t_ref[0]


def summarize(args, recs, t0, rnd, n):
    ok = [r for r in recs if r.get("ok")]
    s = {"type": "summary", "round": rnd, "n": n, "ok": len(ok), "label": args.label}
    if not ok:
        return s
    ptok = sum(r["prompt_n"] or 0 for r in ok)
    s["prompt_n_total"] = ptok
    s["cache_n_total"] = sum(r.get("cache_n") or 0 for r in ok)
    t_first_last = max(r["t_first"] for r in ok)
    t_end_all = max(r["t_end"] for r in ok)
    # prefill window: release -> last first token
    s["prefill_window_s"] = round(t_first_last - t0, 2)
    s["agg_prefill_tps"] = round(ptok / (t_first_last - t0), 1) if t_first_last > t0 else None
    s["sum_server_pps"] = round(sum(r["pps"] or 0 for r in ok), 1)
    s["ttft_s"] = [r["ttft"] for r in recs if r.get("ok")]
    s["gpu_prefill"] = gpu_stats(t0, t_first_last)
    s["cpu_prefill"] = cpu_stat(t0, t_first_last) if args.server_pid else None
    # generation: overlap window = last first token -> first end
    tot = sum(r["tokens"] for r in ok)
    s["tokens"] = tot
    w0, w1 = t_first_last, min(r["t_end"] for r in ok)
    s["gen_window"] = "overlap"
    if w1 - w0 < 2.0:
        w0, w1, s["gen_window"] = min(r["t_first"] for r in ok), t_end_all, "full"
    s["gen_window_s"] = round(w1 - w0, 2)
    inwin = sum(sum(1 for c in r["_chunks"] if w0 <= c <= w1) for r in ok)
    s["agg_gen_tps_window"] = round(inwin / (w1 - w0), 1) if w1 > w0 else None
    s["agg_gen_tps_total"] = round(tot / max(t_end_all - min(r["t_first"] for r in ok), 1e-3), 1)
    s["sum_server_tps"] = round(sum(r["tps"] or 0 for r in ok), 1)
    s["mean_req_tps"] = round(sum(r["tps"] or 0 for r in ok) / len(ok), 1)
    dn = sum(r["draft_n"] or 0 for r in ok)
    s["accept"] = round(sum(r["draft_n_accepted"] or 0 for r in ok) / dn, 3) if dn else None
    st = [(r["predicted_ms"] or 0) / (r["draft_n"] or r["tokens"] or 1) for r in ok]
    s["step_ms"] = round(sum(st) / len(st), 2)
    s["gpu_gen"] = gpu_stats(w0, w1)
    s["cpu_gen"] = cpu_stat(w0, w1) if args.server_pid else None
    s["gpu_all"] = gpu_stats(t0, t_end_all)
    return s


def print_round(rnd_name, recs, s):
    print(f"[{ts()}] {rnd_name} done: {s['ok']}/{len(recs)} ok", flush=True)
    for r in recs:
        if r.get("ok"):
            print(f"    prompt {r['prompt']} slot {r.get('slot')} prompt_n={r['prompt_n']} cache_n={r.get('cache_n')} "
                  f"prompt_ms={fmt(r['prompt_ms'], 0)} pps={fmt(r['pps'], 0)} ttft={r['ttft']}s tokens={r['tokens']}"
                  f"(chunks {r['chunks']}) tps={fmt(r['tps'])} draft {r['draft_n_accepted']}/{r['draft_n']} "
                  f"wall={r['wall']}s md5={r['md5'][:8]} timings={'yes' if r['has_timings'] else 'NO'}", flush=True)
        else:
            print(f"    prompt {r.get('prompt')} ERROR {r.get('error')} (chunks {r.get('chunks')})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--n", type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument("--total", type=int, default=977000, help="target total prompt tokens over all requests")
    ap.add_argument("--npredict", type=int, default=600)
    ap.add_argument("--npredict2", type=int, default=1500, help="round 2 n_predict (the all-N-generating measurement)")
    ap.add_argument("--ctx", type=int, default=1048576)
    ap.add_argument("--chars-per-token", type=float, default=CHARS_PER_TOKEN)
    ap.add_argument("--context-file", default=CONTEXT_FILE)
    ap.add_argument("--round2", action="store_true", help="second round: cache_prompt true, same prompts, other suffix")
    ap.add_argument("--server-pid", type=int, default=0)
    ap.add_argument("--label", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-text", action="store_true")
    ap.add_argument("--progress", action="store_true", help="ask for prompt_progress chunks (heartbeat shows them)")
    ap.add_argument("--stagger1", type=float, default=0.0, help="round 1: request k is sent k*S s after the release")
    ap.add_argument("--stagger2", type=float, default=0.0, help="round 2: request k is sent k*S s after the release")
    ap.add_argument("--ids2", action="store_true",
                    help="round 2 sends token ids (tokenized before the release): with a short --stagger2 every request reaches "
                         "the server within the first batch of slot 0, so the batch history does not depend on the server speed")
    ap.add_argument("--chat-budget", type=int, default=None,
                    help="use /v1/chat/completions; value = reasoning_budget_tokens (0 = chat without a budget)")
    args = ap.parse_args()
    n = args.n
    need = args.total + (args.npredict + (args.npredict2 if args.round2 else 0)) * n + 200 * n
    if need > args.ctx:
        print(f"REFUSED: total {args.total} + (npredict {args.npredict}"
              f"{' + npredict2 ' + str(args.npredict2) if args.round2 else ''}) x {n} + suffixes = {need} > ctx {args.ctx}",
              file=sys.stderr)
        return 2
    prompts, offs, note = make_prompts(args.context_file, n, args.total, args.chars_per_token)
    p1 = [p + Q1 for p in prompts]
    p2 = [p + Q2 for p in prompts]
    fout = open(args.out, "a", encoding="utf-8")

    def emit(obj):
        fout.write(json.dumps({k: v for k, v in obj.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
        fout.flush()

    emit({"type": "header", "label": args.label, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args),
          "offsets": offs, "prompt_chars": [len(p) for p in p1], "note": note})
    print(f"[{ts()}] START label={args.label!r} n={n} total={args.total} npredict={args.npredict} "
          f"npredict2={args.npredict2 if args.round2 else '-'} round2={args.round2} "
          f"chars/token={args.chars_per_token} prompt_chars={[len(p) for p in p1]} offsets={offs} "
          f"server_pid={args.server_pid or '-'}", flush=True)
    if note:
        print(note, flush=True)

    gcsv = args.out[:-6] + ".gpu.csv" if args.out.endswith(".jsonl") else args.out + ".gpu.csv"
    th = [threading.Thread(target=gpu_sampler, args=(gcsv,), daemon=True), threading.Thread(target=heartbeat, daemon=True)]
    if args.server_pid:
        th.append(threading.Thread(target=cpu_sampler, args=(args.server_pid,), daemon=True))
    for t in th:
        t.start()
    time.sleep(3)   # a few idle GPU samples before the release

    rows = []
    rounds = [("round1", 1, p1, {"cache_prompt": False})]
    if args.round2:
        rounds.append(("round2", 2, p2, {"cache_prompt": True}))
    bad = 0
    for name, rnd, pr, extra in rounds:
        texts = None
        if rnd == 2 and args.ids2 and args.chat_budget is None:
            texts = pr
            pr = [tokenize(args, t) for t in pr]
            print(f"[{ts()}] {name}: prompts tokenized for --ids2: {[len(x) for x in pr]} tokens", flush=True)
        recs, t0 = run_round(args, pr, rnd, extra, name, texts)
        s = summarize(args, recs, t0, rnd, n)
        for r in recs:
            emit(r)
        emit(s)
        print_round(name, recs, s)
        rows.append((name, s))
        bad += sum(1 for r in recs if not r.get("ok"))
        if bad:
            print(f"[{ts()}] errors in {name}, skipping the remaining rounds", flush=True)
            break
        time.sleep(3)
    time.sleep(2)
    STOP.set()

    print(f"\n== {args.label} n={n} total={args.total} npredict={args.npredict} ==")
    for name, s in rows:
        if "agg_prefill_tps" not in s:
            print(f"{name}: no successful request")
            continue
        print(f"{name}: prompt_n total {s['prompt_n_total']} (cache_n {s['cache_n_total']})  prefill window {s['prefill_window_s']} s  "
              f"AGG PREFILL {fmt(s['agg_prefill_tps'], 0)} tok/s (sum of server pps {fmt(s['sum_server_pps'], 0)})  TTFT {s['ttft_s']}")
        for w, key in (("prefill", "gpu_prefill"), ("gen", "gpu_gen")):
            g = "  ".join(f"g{i}:{fmt(v['util'], 0)}%/{fmt(v['power'], 0)}W/{fmt(v['mem_max'], 0)}MiB" for i, v in s[key].items())
            c = s.get("cpu_prefill" if w == "prefill" else "cpu_gen") or {}
            cs = "/".join(fmt(c.get(k)) for k in ("main", "proc"))
            print(f"   {w:7s} util/W/VRAMmax {g}  CPU main/proc {cs}%")
        print(f"   gen: tokens {s['tokens']}  agg {fmt(s['agg_gen_tps_window'])} tok/s over {s['gen_window_s']} s ({s['gen_window']} window), "
              f"total-span {fmt(s['agg_gen_tps_total'])}, sum server tps {fmt(s['sum_server_tps'])}, mean/req {fmt(s['mean_req_tps'])}, "
              f"step {fmt(s['step_ms'], 2)} ms, accept {fmt(s['accept'], 3)}")
    peak = {}
    for smp in SAMPLES_GPU:
        peak[smp[1]] = max(peak.get(smp[1], 0), smp[4])
    if args.server_pid:
        print(f"server RSS peak: {RSS['max_kb'] / 1048576:.2f} GiB")
    print("VRAM peak over the whole run: " + " ".join(f"g{i}:{v:.0f}MiB" for i, v in sorted(peak.items())))
    print(f"[{ts()}] DONE errors={bad} out={args.out} gpu_csv={gcsv}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
