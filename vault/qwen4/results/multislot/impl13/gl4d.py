#!/usr/bin/env python3
"""For each GPU1 gap > thr: host calls between the last cudaStreamSynchronize longer than 5 us (end of the wait for
the previous decode / sampling) and the dev0 graph launch that ends the gap, grouped by name, plus memcpy bytes/kind/dev.
Groups gaps by the graph exec ids launched (= which decode). usage: gl4.py TRACE.sqlite thr_us"""
import sqlite3, sys, bisect, collections, statistics as st
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
thr = float(sys.argv[2]) * 1e3; DEV = int(sys.argv[3])
S = dict(c.execute("SELECT id, value FROM StringIds"))
G = {r[0]: r[1:] for r in c.execute("SELECT correlationId, deviceId, start, graphExecId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE start > 0")}
M = {r[0]: r[1:] for r in c.execute("SELECT correlationId, bytes, copyKind, deviceId, start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY")}
tid = c.execute("SELECT globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME GROUP BY globalTid ORDER BY count(*) DESC LIMIT 1").fetchone()[0]
rt = c.execute("SELECT start, end, nameId, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid=? ORDER BY start", (tid,)).fetchall()
rs = [r[0] for r in rt]; nm = [S[r[2]].split('_v')[0] for r in rt]
t0, t1 = c.execute("SELECT min(start), max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
ev = c.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=? AND start>=? AND end<=? UNION ALL "
               "SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (DEV, t0, t1, DEV)).fetchall()
ev.sort(); U = []
for s, e in ev:
    if U and s <= U[-1][1]: U[-1][1] = max(U[-1][1], e)
    else: U.append([s, e])
grp = collections.defaultdict(list)
for k in range(1, len(U)):
    a, b = U[k-1][1], U[k][0]
    if b - a <= thr: continue
    i = bisect.bisect_left(rs, b) - 1
    while i > 0 and not (nm[i] == 'cudaGraphLaunch' and G.get(rt[i][3], (-1,))[0] == 0): i -= 1
    L0 = i
    j = L0 - 1
    while j > 0 and not (nm[j] in ('cudaStreamSynchronize', 'cudaEventSynchronize') and rt[j][1] - rt[j][0] > 5000 and rt[j][1] > a): j -= 1
    if j <= 0 or rt[j][1] < a: j = bisect.bisect_left(rs, a)
    W = rt[j][1]
    cnt = collections.Counter(); tim = collections.Counter(); mb = collections.Counter()
    for q in range(j + 1, L0):
        cnt[nm[q]] += 1; tim[nm[q]] += rt[q][1] - rt[q][0]
        if nm[q] == 'cudaMemcpyAsync' and rt[q][3] in M:
            by, kind, dv = M[rt[q][3]][:3]; mb['k%d d%d %dB' % (kind, dv, by)] += 1
    ex = G[rt[L0][3]][2]
    grp[ex].append(dict(gap=b - a, wait_end_to_launch=rt[L0][0] - W, nocall=(rt[L0][0] - W) - sum(tim.values()), cnt=cnt, tim=tim, mb=mb, lw=rt[L0][1]-rt[L0][0]))
for ex, v in sorted(grp.items(), key=lambda x: -len(x[1])):
    print('exec %d: %d gaps, gap mean %.0f us; last long sync end -> dev0 launch mean %.0f us (no-call CPU %.0f), dev0 launch %.0f us' % (
        ex, len(v), st.mean(x['gap'] for x in v)/1e3, st.mean(x['wait_end_to_launch'] for x in v)/1e3, st.mean(x['nocall'] for x in v)/1e3, st.mean(x['lw'] for x in v)/1e3))
    C = collections.Counter(); T = collections.Counter(); B = collections.Counter()
    for x in v: C.update(x['cnt']); T.update(x['tim']); B.update(x['mb'])
    print('   calls: ' + ', '.join('%s %.1f x %.0f us' % (n, C[n]/len(v), T[n]/len(v)/1e3) for n in C))
    print('   memcpys: ' + ', '.join('%s %.1f' % (n, B[n]/len(v)) for n, _ in B.most_common(12)))
