#!/usr/bin/env python3
"""nsys_gaps.py trace.sqlite [MIN_US]: GPU0 idle gaps longer than MIN_US (union of graph records and kernels) and the
CUDA runtime calls of the host that overlap them (sum by name), plus the runtime-call totals over the window."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); c = db.cursor(); S = dict(c.execute("SELECT id, value FROM StringIds").fetchall())
mn = float(sys.argv[2]) if len(sys.argv) > 2 else 200
k = c.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=0").fetchall()
t0, t1 = min(s for s, e in k), max(e for s, e in k)
g = c.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=0 AND start>=? AND end<=?", (t0, t1)).fetchall()
iv = sorted(k + g); gaps = []; last = None
for s, e in iv:
    if last is not None and s - last > mn * 1e3:
        gaps.append((last, s))
    last = e if last is None else max(last, e)
W = (t1 - t0) / 1e9
rt = c.execute("SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start>=? AND end<=?", (t0, t1)).fetchall()
tot = collections.Counter(); cnt = collections.Counter(); ing = collections.Counter()
import bisect
gs = [a for a, b in gaps]
for s, e, n in rt:
    nm = S.get(n, str(n)).split("_v")[0]
    tot[nm] += (e - s) / 1e6; cnt[nm] += 1
    i = bisect.bisect_right(gs, s) - 1
    for j in (i, i + 1):
        if 0 <= j < len(gaps):
            a, b = gaps[j]; ov = min(e, b) - max(s, a)
            if ov > 0: ing[nm] += ov / 1e6
gt = sum(b - a for a, b in gaps) / 1e6
print(f"window {W*1e3:.0f} ms, gaps > {mn:.0f} us on GPU0: {len(gaps)}, total {gt:.1f} ms ({gt/W/10:.1f} %), mean {gt/max(len(gaps),1):.2f} ms")
print(f"runtime calls overlapping those gaps: {sum(ing.values()):.1f} ms; the rest of the gap time is host CPU outside CUDA calls")
for nm, v in ing.most_common(8):
    print(f"   in gaps {v:7.2f} ms  {nm}")
print("runtime totals over the window (ms, count):")
for nm, v in tot.most_common(10):
    print(f"   {v:8.2f} ms  n={cnt[nm]:6d}  {nm}")
