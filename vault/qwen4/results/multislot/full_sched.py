#!/usr/bin/env python3
"""full_sched.py SERVER_LOG: per task, server-relative times of launch, prompt progress lines, prompt end (= launch-free
estimate: first n_gen line or release minus eval time), prompt eval and eval numbers. Shows whether concurrent prefills
were interleaved or one slot after another."""
import re, sys

T = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")


def tsec(line):
    m = T.match(line)
    if not m:
        return None
    h, s, ms, us = (int(x) for x in m.groups())
    return h * 60 + s + ms / 1e3 + us / 1e6   # first field is minutes in this log format


tasks = {}
for line in open(sys.argv[1], errors="replace"):
    t = tsec(line)
    m = re.search(r"id +(\d+) \| task (\d+) \|", line)
    if t is None or not m:
        continue
    slot, task = int(m.group(1)), int(m.group(2))
    d = tasks.setdefault(task, {"slot": slot, "prog": []})
    if "processing task" in line:
        d["launch"] = t
    elif "prompt processing, n_tokens" in line:
        n = int(re.search(r"n_tokens = +(\d+)", line).group(1))
        d["prog"].append((round(t, 2), n))
    elif "prompt eval time" in line:
        mm = re.search(r"= +([\d.]+) ms / +(\d+) tokens", line)
        d["pe_ms"], d["pe_n"] = float(mm.group(1)), int(mm.group(2))
    elif "       eval time" in line:
        mm = re.search(r"= +([\d.]+) ms / +(\d+) tokens", line)
        d["ev_ms"], d["ev_n"] = float(mm.group(1)), int(mm.group(2))
    elif "release" in line:
        d["release"] = t
    elif "draft acceptance" in line:
        d["acc"] = line.split("draft acceptance =")[1].strip()
for task, d in sorted(tasks.items()):
    if "launch" not in d:
        continue
    rel = d.get("release")
    pend = rel - d["ev_ms"] / 1e3 if rel and "ev_ms" in d else None
    pstart = pend - d["pe_ms"] / 1e3 if pend and "pe_ms" in d else None
    prog = d["prog"]
    print(f"task {task:5d} slot {d['slot']} launch {d['launch']:.2f} prompt {pstart and round(pstart, 2)} -> "
          f"{pend and round(pend, 2)} ({d.get('pe_n')} tok, {d.get('pe_ms', 0) / 1e3:.2f} s) release {rel and round(rel, 2)} "
          f"eval {d.get('ev_n')} tok {d.get('ev_ms', 0) / 1e3:.2f} s | {d.get('acc', '')} | progress lines {len(prog)}"
          + (f" first/last {prog[0]} {prog[-1]}" if prog else ""))
