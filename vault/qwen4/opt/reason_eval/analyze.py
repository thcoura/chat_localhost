#!/usr/bin/env python3
"""Summary of an AIME run: accuracy per effort level with the cue, without it (strict cutoff and free continuation),
tokens, paired tests, per-GPU utilization and power. usage: analyze.py RUN_ID"""
import json, os, sys, random, statistics, math, time
from collections import defaultdict
ID = sys.argv[1]; R = "$MODELS_DIR/qwen4/results/reason_eval"
runs = [r for r in map(json.loads, open(f"{R}/aime_{ID}.jsonl", encoding="utf-8")) if "error" not in r]
cf = {}
if os.path.exists(f"{R}/cf_{ID}.jsonl"):
    cf = {(r["arm"], r["set"], r["id"], r["rep"]): r for r in map(json.loads, open(f"{R}/cf_{ID}.jsonl", encoding="utf-8"))}
arms = [a for a in ("low", "high", "xhigh") if any(r["arm"] == a for r in runs)]
key = lambda r: (r["set"], r["id"], r["rep"])

def mcnemar(b, c):  # exact two-sided
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)

def boot(pairs, n=4000):  # cluster bootstrap over problems of the mean difference; pairs: {problem: [diffs]}
    ks = list(pairs); rnd = random.Random(1); out = []
    for _ in range(n):
        s = [d for k in (rnd.choice(ks) for _ in ks) for d in pairs[k]]
        out.append(100 * sum(s) / len(s))
    out.sort()
    return out[int(0.025 * n)], out[int(0.975 * n)]

print(f"Run {ID}: {len(runs)} runs, arms {arms}, written {time.strftime('%Y-%m-%d %H:%M')}")
print("Completed runs per repetition:", {a: [sum(1 for r in runs if r['arm'] == a and r['rep'] == k) for k in range(3)] for a in arms})
print()
print("effort | runs | with cue | 2024 | 2025 | reached budget | of those right with cue | strict cutoff | free continuation | mean tokens | median | finish=length | answer not boxed")
by = {a: {key(r): r for r in runs if r["arm"] == a} for a in arms}
for a in arms:
    rs = list(by[a].values()); n = len(rs)
    acc = lambda xs: f"{100 * sum(x['correct'] for x in xs) / max(len(xs), 1):.1f}%"
    hits = [r for r in rs if r["hit"]]
    strict = sum(r["correct"] and not r["hit"] for r in rs)
    have_cf = [r for r in hits if (a,) + key(r) in cf]
    free = strict + sum(cf[(a,) + key(r)]["correct"] for r in have_cf)
    free_s = f"{100 * free / n:.1f}%" if len(have_cf) == len(hits) else f"pending ({len(have_cf)}/{len(hits)} continued)"
    toks = [r["completion_tokens"] for r in rs]
    print(f"{a:6s} | {n} | {acc(rs)} ({sum(r['correct'] for r in rs)}) | {acc([r for r in rs if r['set'] == 'aime_2024'])} | {acc([r for r in rs if r['set'] == 'aime_2025'])} | "
          f"{len(hits)} ({100 * len(hits) / n:.1f}%) | {sum(r['correct'] for r in hits)} | {100 * strict / n:.1f}% | {free_s} | {statistics.mean(toks):.0f} | {statistics.median(toks):.0f} | "
          f"{sum(r['finish'] == 'length' for r in rs)} | {sum(r['how'] != 'boxed' for r in rs)}")
print()
print("Cue effect inside each effort level (same reasoning, with the cue vs continued without it):")
for a in arms:
    hs = [r for r in by[a].values() if r["hit"] and (a,) + key(r) in cf]
    b = sum(r["correct"] and not cf[(a,) + key(r)]["correct"] for r in hs); c = sum(cf[(a,) + key(r)]["correct"] and not r["correct"] for r in hs)
    closed = sum(cf[(a,) + key(r)]["closed"] for r in hs)
    print(f"  {a:6s}: {len(hs)} runs reached the budget; right only with cue {b}, right only without {c}, exact McNemar p = {mcnemar(b, c):.3f}; "
          f"without the cue {closed} of them finished thinking in the tokens left")
print()
print("Effort levels compared on the same (problem, repetition), with the cue:")
for x, y in (("xhigh", "high"), ("high", "low"), ("xhigh", "low")):
    if x in by and y in by:
        ks = [k for k in by[x] if k in by[y]]
        b = sum(by[x][k]["correct"] and not by[y][k]["correct"] for k in ks); c = sum(by[y][k]["correct"] and not by[x][k]["correct"] for k in ks)
        pairs = defaultdict(list)
        for k in ks:
            pairs[k[:2]].append(by[x][k]["correct"] - by[y][k]["correct"])
        lo, hi = boot(pairs) if pairs else (0, 0)
        tx = statistics.mean(by[x][k]["completion_tokens"] for k in ks); ty = statistics.mean(by[y][k]["completion_tokens"] for k in ks)
        print(f"  {x} minus {y}: {100 * (b - c) / max(len(ks), 1):+.1f} points on {len(ks)} pairs (95% interval {lo:+.1f} to {hi:+.1f}, by problem), "
              f"only {x} right {b}, only {y} right {c}, exact McNemar p = {mcnemar(b, c):.3f}; tokens {tx:.0f} vs {ty:.0f} ({100 * (tx / ty - 1):+.0f}%)")
print()
# per-GPU utilization and power over the evaluation window
t0 = min(time.mktime(time.strptime(r["t_start"], "%Y-%m-%d %H:%M:%S")) for r in runs)
t1 = max(time.mktime(time.strptime(r["t_end"], "%Y-%m-%d %H:%M:%S")) for r in runs)
g = defaultdict(lambda: [[], [], []])
if os.path.exists(f"{R}/gpu_{ID}.csv"):
    for line in open(f"{R}/gpu_{ID}.csv"):
        f = [x.strip() for x in line.split(",")]
        try:
            t = time.mktime(time.strptime(f[0].split(".")[0], "%Y/%m/%d %H:%M:%S"))
            if t0 <= t <= t1:
                g[int(f[1])][0].append(float(f[2])); g[int(f[1])][1].append(float(f[3])); g[int(f[1])][2].append(float(f[4]))
        except (ValueError, IndexError):
            pass
tok = sum(r["completion_tokens"] for r in runs)
print(f"Evaluation window: {time.strftime('%H:%M', time.localtime(t0))} to {time.strftime('%H:%M', time.localtime(t1))} ({(t1 - t0) / 3600:.2f} h), "
      f"{tok} generated tokens, {tok / max(t1 - t0, 1):.0f} tok/s aggregate with 4 slots")
for i in sorted(g):
    u, w, m = g[i]
    print(f"  GPU{i}: utilization mean {statistics.mean(u):.0f}% (samples at or above 90%: {100 * sum(x >= 90 for x in u) / len(u):.0f}%), "
          f"power mean {statistics.mean(w):.0f} W, max {max(w):.0f} W, VRAM peak {max(m):.0f} MiB, {len(u)} samples at 1 Hz")
acc_d = [r["draft_n_accepted"] / r["draft_n"] for r in runs if r.get("draft_n")]
if acc_d:
    print(f"  MTP draft acceptance: mean {statistics.mean(acc_d):.3f}; single-request speed reported by the server: mean {statistics.mean(r['tps'] for r in runs):.0f} tok/s per slot")
