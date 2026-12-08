#!/usr/bin/env python3
"""full_phases.py RUN.jsonl RUN.gpu.csv SERVER_LOG: GPU util/power per phase of round 1, phases from the server log
(prompt intervals of each slot from full_sched-style parsing), aligned on the first launch line = first request t_send."""
import json, re, sys, subprocess
j, g, log = sys.argv[1:4]
recs = [json.loads(l) for l in open(j)]
r1 = [r for r in recs if r.get("type") == "request" and r["round"] == 1]
t_rel0 = min(r["t_send"] for r in r1)
T = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")
def ts(l):
    m = T.match(l); a, b, c, d = map(int, m.groups()); return a * 60 + b + c / 1e3 + d / 1e6
first = None; tasks = {}
for l in open(log, errors="replace"):
    m = re.search(r"id +(\d+) \| task (\d+) \|", l)
    if not m or not T.match(l): continue
    t = ts(l); s, k = int(m.group(1)), int(m.group(2))
    d = tasks.setdefault(k, {"slot": s})
    if "processing task" in l:
        d["launch"] = t; first = t if first is None else first
    elif "prompt eval time" in l: d["pe"] = float(re.search(r"= +([\d.]+) ms", l).group(1)) / 1e3
    elif "       eval time" in l: d["ev"] = float(re.search(r"= +([\d.]+) ms", l).group(1)) / 1e3
    elif "release" in l: d["rel"] = t
off = t_rel0 - first
ph = []
for k, d in sorted(tasks.items()):
    if "rel" in d and "ev" in d and "pe" in d and d["pe"] > 5:
        pend = d["rel"] - d["ev"]; ph.append((d["slot"], pend - d["pe"] + off, pend + off))
gs = []
for l in open(g):
    p = l.strip().split(",")
    if p[0] == "epoch": continue
    gs.append((float(p[0]), int(p[2]), float(p[3]), float(p[4])))
def st(a, b):
    out = []
    for gi in (0, 1):
        v = [x for x in gs if x[1] == gi and a <= x[0] <= b]
        out.append(f"g{gi} {sum(x[2] for x in v)/len(v):.0f}%/{sum(x[3] for x in v)/len(v):.0f}W" if v else f"g{gi} -")
    return " ".join(out) + f" (n={len([x for x in gs if x[1]==0 and a<=x[0]<=b])})"
# the prompt interval of the slot that started alone (only its first ubatches) is long and overlapped: report by time order
ph.sort(key=lambda x: x[2])
prev = t_rel0
for s, a, b in ph:
    a2 = max(a, prev)
    print(f"slot {s} prompt end at +{b - t_rel0:.1f} s: exclusive window +{a2 - t_rel0:.1f}..+{b - t_rel0:.1f} s ({b - a2:.1f} s): {st(a2 + 1, b - 1)}")
    prev = b
