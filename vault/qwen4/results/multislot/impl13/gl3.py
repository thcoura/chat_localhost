#!/usr/bin/env python3
"""For each decode start (GPU1 gap > thr us ends): skew of graph starts dev1-dev0, and in the first all-reduce after it
the start skew of the AR kernels (dev1 - dev0: >0 means GPU0 waits for GPU1). Also the same AR skew over all ARs.
usage: gl3.py TRACE.sqlite thr_us"""
import sqlite3, sys, bisect, statistics as st
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
thr = float(sys.argv[2]) * 1e3
S = dict(c.execute("SELECT id, value FROM StringIds"))
arid = [i for i, v in S.items() if v == 'ggml_cuda_ar_kernel']
t0, t1 = c.execute("SELECT min(start), max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
def union(d):
    ev = c.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=? AND start>=? AND end<=? UNION ALL "
                   "SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (d, t0, t1, d)).fetchall()
    ev.sort(); U = []
    for s, e in ev:
        if U and s <= U[-1][1]: U[-1][1] = max(U[-1][1], e)
        else: U.append([s, e])
    return U
U0, U1 = union(0), union(1)
ar = {d: c.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=? AND shortName IN (%s) ORDER BY start" % ','.join(map(str, arid)), (d,)).fetchall() for d in (0, 1)}
assert len(ar[0]) == len(ar[1])
a0s = [a[0] for a in ar[0]]
skew_all = [ar[1][k][0] - ar[0][k][0] for k in range(len(ar[0]))]
print('all ARs %d: start skew dev1-dev0 mean %.1f us; GPU0 waits (sum of positive) %.1f us/step, GPU1 waits %.1f us/step' % (
    len(skew_all), st.mean(skew_all)/1e3, sum(max(0, s) for s in skew_all)/159/1e3, sum(max(0, -s) for s in skew_all)/159/1e3))
U0s = [u[0] for u in U0]
gs, fs, ns = [], [], 0
for k in range(1, len(U1)):
    if U1[k][0] - U1[k-1][1] <= thr: continue
    b1 = U1[k][0]
    j = bisect.bisect_right(U0s, b1) - 1   # dev0 busy block containing/preceding
    b0 = U0[j][0]
    if b1 - b0 > 2e6: continue
    q = bisect.bisect_left(a0s, b1)
    if q >= len(a0s): continue
    gs.append(b1 - b0); fs.append(ar[1][q][0] - ar[0][q][0]); ns += 1
print('decode starts %d: graph start skew dev1-dev0 mean %.1f median %.1f us; first AR start skew mean %.1f median %.1f us; GPU0 waits there %.1f us/step' % (
    ns, st.mean(gs)/1e3, st.median(gs)/1e3, st.mean(fs)/1e3, st.median(fs)/1e3, sum(max(0, f) for f in fs)/159/1e3))
