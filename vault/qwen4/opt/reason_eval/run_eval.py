#!/usr/bin/env python3
"""AIME 2024 + 2025 on the local server: reasoning effort (low / high / xhigh) with a reasoning budget and the
wind-down cue. One JSON line per run, appended as it finishes, so the queue can be stopped and resumed.

Order: repetition 0 of every problem and arm first, then repetition 1, then 2 (a complete one-repetition
comparison exists after a third of the time).

Usage: run_eval.py OUT.jsonl [--reps 3] [--limit N] [--arms low,high,xhigh] [--budget 28672] [--max-tokens 32768]
"""
import argparse, json, os, re, sys, threading, time, urllib.request

BASE = os.environ.get("QBASE", "http://127.0.0.1:8081")
AIME = "$MODELS_DIR/qwen4/prompts/aime"
# Qwen's documented early-stop text; the server appends the end-of-thinking tag after it
CUE = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n"
CUE_MARK = "Considering the limited time by the user, I have to give the solution"
PROMPT = ("Solve the following AIME math competition problem. Show your reasoning clearly "
          "and put the final integer answer (0 to 999) inside \\boxed{...}.\n\n")
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def extract(content):
    """(answer, how): last integer of the last \\boxed{}, else the fallbacks of the original evaluation."""
    boxes = BOXED_RE.findall(content or "")
    if boxes:
        nums = re.findall(r"-?\d+", boxes[-1].replace(",", ""))
        if nums:
            return int(nums[-1]), "boxed"
    m = re.findall(r"####\s*(-?\d+)", content or "")
    if m:
        return int(m[-1]), "hash"
    m = re.findall(r"\b\d{1,3}\b", (content or "")[-200:])
    if m:
        return int(m[-1]), "tail"
    return None, "none"


def load_problems():
    out = []
    for f in ("aime_2024", "aime_2025"):
        out += json.load(open(f"{AIME}/{f}.json", encoding="utf-8"))
    return out


def stream_chat(body, live):
    """Streamed chat completion: the text is appended to the live file as it arrives."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    reasoning, content, finish, usage, timings = [], [], None, {}, {}
    in_answer = False
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ch = json.loads(data)
            if "error" in ch:
                raise RuntimeError(str(ch["error"])[:200])
            if ch.get("usage"):
                usage = ch["usage"]
            if ch.get("timings"):
                timings = ch["timings"]
            for c in ch.get("choices", []):
                d = c.get("delta", {})
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"])
                    live.write(d["reasoning_content"])
                if d.get("content"):
                    if not in_answer:
                        in_answer = True
                        live.write("\n\n----- resposta -----\n")
                    content.append(d["content"])
                    live.write(d["content"])
                if c.get("finish_reason"):
                    finish = c["finish_reason"]
            live.flush()
    return "".join(reasoning), "".join(content), finish, usage, timings


def run_one(task, args, live):
    p = task["p"]
    body = {"messages": [{"role": "user", "content": PROMPT + p["problem"]}],
            "max_tokens": args.max_tokens, "seed": task["seed"], "cache_prompt": False,
            "reasoning_effort": task["arm"],
            "reasoning_budget_tokens": args.budget, "reasoning_budget_message": CUE}
    t0 = time.time()
    err = None
    for attempt in range(3):
        live.write(f"\n\n===== [{time.strftime('%H:%M:%S')}] esforço {task['arm']} | {p['set']} problema {p['id']} | repetição {task['rep']}"
                   f"{' | tentativa ' + str(attempt + 1) if attempt else ''} =====\n{p['problem']}\n\n----- raciocínio -----\n")
        live.flush()
        try:
            reasoning, content, finish, usage, tm = stream_chat(body, live)
            if not usage:
                raise RuntimeError("stream ended without usage")
            n_attempts = attempt + 1
            break
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:200]
            live.write(f"\n[erro: {err}]\n"); live.flush()
            time.sleep(5)
    else:
        return {"arm": task["arm"], "set": p["set"], "id": p["id"], "rep": task["rep"], "error": err}
    ans, how = extract(content)
    r = {"arm": task["arm"], "set": p["set"], "id": p["id"], "rep": task["rep"], "seed": task["seed"],
         "gold": p["answer"], "answer": ans, "how": how, "correct": ans == p["answer"],
         "hit": CUE_MARK in reasoning, "finish": finish, "attempts": n_attempts, "retry_error": err,
         "completion_tokens": usage["completion_tokens"], "prompt_tokens": usage["prompt_tokens"],
         "tps": round(tm.get("predicted_per_second", 0), 1), "wall": round(time.time() - t0, 1),
         "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
         "t_start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)), "t_end": time.strftime("%Y-%m-%d %H:%M:%S"),
         "reasoning": reasoning, "content": content}
    live.write(f"\n\n===== [{time.strftime('%H:%M:%S')}] fim: {r['completion_tokens']} tokens, {r['wall']} s, resposta {ans}, "
               f"gabarito {p['answer']}, {'CERTO' if r['correct'] else 'ERRADO'}{', aviso de encerramento acionado' if r['hit'] else ''} =====\n")
    live.flush()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="first N problems of each set only (smoke test)")
    ap.add_argument("--arms", default="low,high,xhigh")
    ap.add_argument("--budget", type=int, default=28672)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    probs = load_problems()
    if args.limit:
        probs = [p for s in ("aime_2024", "aime_2025") for p in [q for q in probs if q["set"] == s][:args.limit]]
    arms = args.arms.split(",")
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            r = json.loads(line)
            if "error" not in r:
                done.add((r["arm"], r["set"], r["id"], r["rep"]))
    tasks = []
    for rep in range(args.reps):
        for i, p in enumerate(probs):
            for arm in arms:
                if (arm, p["set"], p["id"], rep) not in done:
                    tasks.append({"arm": arm, "p": p, "rep": rep, "seed": 42 + rep * 10000 + i})
    total = len(tasks)
    print(f"[{time.strftime('%H:%M:%S')}] START tasks={total} already_done={len(done)} arms={arms} reps={args.reps} "
          f"problems={len(probs)} budget={args.budget} max_tokens={args.max_tokens} workers={args.workers}", flush=True)

    lock = threading.Lock()
    it = iter(tasks)
    stat = {"n": 0, "tok": 0, "t0": time.time(), "err": 0, "retried": 0}
    acc = {a: [0, 0, 0] for a in arms}  # correct, runs, hits
    fout = open(args.out, "a", encoding="utf-8")

    def worker(w):
        live = open(f"{os.path.splitext(args.out)[0]}.live{w}.txt", "a", encoding="utf-8")
        while True:
            with lock:
                task = next(it, None)
            if task is None:
                return
            r = run_one(task, args, live)
            with lock:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                fout.flush()
                stat["n"] += 1
                if "error" in r:
                    stat["err"] += 1
                    print(f"[{time.strftime('%H:%M:%S')}] ERROR {r['arm']} {r['set']} {r['id']} rep{r['rep']}: {r['error']}", flush=True)
                    continue
                stat["tok"] += r["completion_tokens"]
                if r.get("attempts", 1) > 1:
                    stat["retried"] += 1
                    print(f"[{time.strftime('%H:%M:%S')}] RETRIED {r['arm']} {r['set']} {r['id']} rep{r['rep']}: {r['attempts']} attempts, "
                          f"first error {r.get('retry_error')}", flush=True)
                a = acc[r["arm"]]
                a[0] += r["correct"]; a[1] += 1; a[2] += r["hit"]
                el = time.time() - stat["t0"]
                summ = " ".join(f"{k}={v[0]}/{v[1]}(hit {v[2]})" for k, v in acc.items())
                print(f"[{time.strftime('%H:%M:%S')}] {stat['n']}/{total} {r['arm']:5s} {r['set']} id={r['id']:>2s} rep{r['rep']} "
                      f"tok={r['completion_tokens']:5d} {'HIT ' if r['hit'] else ''}fin={r['finish']} ans={r['answer']} gold={r['gold']} "
                      f"{'ok' if r['correct'] else 'WRONG'} | agg {stat['tok'] / el:.0f} tok/s | {summ} | errors {stat['err']} retried {stat['retried']}", flush=True)

    th = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(args.workers)]
    for x in th:
        x.start()
        time.sleep(0.3)
    for x in th:
        x.join()
    el = time.time() - stat["t0"]
    print(f"[{time.strftime('%H:%M:%S')}] DONE run_id={os.getpid()} tasks={stat['n']} errors={stat['err']} retried={stat['retried']} tokens={stat['tok']} "
          f"elapsed={el:.0f}s agg={stat['tok'] / max(el, 1):.0f} tok/s", flush=True)


if __name__ == "__main__":
    main()
