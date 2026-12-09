#!/usr/bin/env python3
# Classify the main-thread perf samples (perf script -F tid,time,ip,sym,dso, LBR stacks) of a server run.
# usage: stacks.py SCRIPT.txt TID STEP_US [N_TOP]
import sys, re, collections, subprocess

path, tid, step_us = sys.argv[1], sys.argv[2], float(sys.argv[3])
ntop = int(sys.argv[4]) if len(sys.argv) > 4 else 60

def dem(names):
    out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.split("\n")
    return dict(zip(names, out))

samples = []
cur = None
t0 = t1 = None
with open(path, errors="replace") as f:
    for line in f:
        if not line.strip():
            if cur is not None:
                samples.append(cur)
            cur = None
            continue
        if not line.startswith("\t") and not line.startswith(" "):
            parts = line.split()
            if parts[0] == tid:
                cur = []
                t = float(parts[1].rstrip(":"))
                t0 = t if t0 is None else t0
                t1 = t
            else:
                cur = None
            continue
        if cur is None:
            continue
        m = re.match(r"\s*[0-9a-f]+ (.*) \((.*)\)$", line.rstrip())
        if m:
            cur.append((m.group(1), m.group(2).split("/")[-1]))
if cur is not None:
    samples.append(cur)

n = len(samples)
dur = t1 - t0
steps = dur * 1e6 / step_us
print(f"main-thread samples {n} over {dur:.2f} s, {n/dur:.0f} Hz, {steps:.0f} steps of {step_us} us")
per = dur * 1e6 / n / steps  # us per sample per step

syms = set(s for st in samples for s, _ in st)
dm = dem(sorted(syms))

CUDA = ("libcuda", "libcudart", "[vdso]", "[kernel")
def owner(st):
    # first frame outside the CUDA runtime/driver and libc
    for s, d in st:
        if d.startswith(CUDA) or d.startswith("libc.so") or d.startswith("libstdc++") or d.startswith("libgomp") or s == "[unknown]":
            continue
        return dm.get(s, s)
    return "?" + (st[-1][1] if st else "")

def cls(st):
    names = [dm.get(s, s) for s, _ in st]
    joined = " | ".join(names)
    wait = any(x in joined for x in ("cuEventSynchronize", "cuStreamSynchronize", "cuCtxSynchronize", "cudaEventSynchronize", "cudaStreamSynchronize"))
    if wait and "ggml_cuda_ar_allreduce" in joined:
        return "wait: all-reduce event"
    if wait:
        return "wait: sync in " + owner(st).split("(")[0][:90]
    if any(x in joined for x in ("cuGraphLaunch", "cudaGraphLaunch")):
        return "launch: cudaGraphLaunch"
    if any(x in joined for x in ("cuMemcpy", "cudaMemcpy")):
        return "copy: cudaMemcpy* in " + owner(st).split("(")[0][:80]
    if any(x in joined for x in ("cuLaunchKernel", "cudaLaunchKernel")):
        return "launch: kernel in " + owner(st).split("(")[0][:80]
    if any(x in joined for x in ("cuEventRecord", "cudaEventRecord", "cuStreamWaitEvent", "cudaStreamWaitEvent", "cuEventQuery", "cudaEventQuery")):
        return "cuda events in " + owner(st).split("(")[0][:80]
    leaf = st[0] if st else ("?", "?")
    if leaf[1].startswith(("libcuda", "libcudart")):
        return "cuda other in " + owner(st).split("(")[0][:80]
    return "cpu: " + owner(st).split("(")[0][:110]

c = collections.Counter(cls(st) for st in samples)
print(f"\n{'us/step':>8} {'%':>6}  class")
for k, v in c.most_common(ntop):
    print(f"{v*per:8.1f} {100*v/n:6.2f}  {k}")

# inclusive: samples whose (truncated) stack contains a frame, for named frames of interest
want = sys.argv[5].split(",") if len(sys.argv) > 5 else []
for w in want:
    v = sum(1 for st in samples if any(w in dm.get(s, s) for s, _ in st))
    print(f"incl {v*per:8.1f} us/step {100*v/n:6.2f}%  frame contains {w!r}")
