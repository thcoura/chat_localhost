#!/usr/bin/env python3
"""overlap_measure.py <sqlite>: per GPU, union of kernel time, union of copy time, and their intersection
(time during which a copy and a kernel run at the same time), over the whole trace."""
import sqlite3, sys
db = sqlite3.connect(sys.argv[1])
def union(iv):
    iv = sorted(iv); out = []
    for s, e in iv:
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out
def total(u): return sum(e - s for s, e in u)
def inter(a, b):
    i = j = 0; t = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0]); e = min(a[i][1], b[j][1])
        if e > s: t += e - s
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    return t
for dev in [r[0] for r in db.execute("select distinct deviceId from CUPTI_ACTIVITY_KIND_KERNEL order by 1")]:
    k = union(db.execute("select start,end from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=?", (dev,)).fetchall())
    c = union(db.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId=? and bytes>1000000", (dev,)).fetchall())
    print(f"GPU{dev}: kernels {total(k)/1e6:.0f} ms, copies(>1MB) {total(c)/1e6:.0f} ms, both at once {inter(k,c)/1e6:.0f} ms")
