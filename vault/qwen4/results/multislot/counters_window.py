#!/usr/bin/env python3
"""counters_window.py SERVER_LOG W0 W1 LABEL: per-step debug counters inside a steady window (server-relative seconds).
steps = META_TIME lines of the target graph (6840 nodes, one target decode per step)."""
import re, sys, collections
TS = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")
def t(l):
    m = TS.match(l)
    if not m: return None
    a, b, c, d = map(int, m.groups()); return a * 60 + b + c / 1e3 + d / 1e6
L = open(sys.argv[1], errors="replace").read().splitlines(); w0, w1 = float(sys.argv[2]), float(sys.argv[3])
mt = collections.defaultdict(list); rf = collections.Counter(); cur = None; ht = []
for l in L:
    tt = t(l)
    if tt is not None: cur = tt
    if cur is None or cur < w0 or cur > w1: continue
    if "META_TIME" in l:
        m = re.search(r"nodes=(\d+) rebuild=(\d) us=(\d+)", l); mt[(int(m.group(1)), int(m.group(2)))].append(int(m.group(3)))
    elif "REUSE_FAIL" in l:
        rf[re.sub(r"\d+ -> \d+|\d+/\d+|\(.*?\)", "#", l.split("REUSE_FAIL ")[1])[:60]] += 1
    elif "HOST_TIME" in l:
        ht.append(l[l.index("HOST_TIME"):][:240])
tgt = sum(len(v) for (n, r), v in mt.items() if n == 6840)
print(f"== {sys.argv[4]}: window {w1 - w0:.2f} s, steps {tgt}, step wall {1000 * (w1 - w0) / tgt:.2f} ms (debug run, not a speed number)")
for k, v in sorted(mt.items(), key=lambda x: -len(x[1])):
    print(f"  nodes {k[0]:5d} rebuild {k[1]}: {len(v) / tgt:.3f}/step, mean {sum(v) / len(v):6.0f} us -> {sum(v) / tgt:6.0f} us/step")
for k, v in rf.most_common(8):
    print(f"  REUSE_FAIL {k}: {v / tgt:.3f}/step")
for h in ht[-2:]:
    print("  ", h)
