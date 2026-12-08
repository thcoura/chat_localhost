#!/usr/bin/env python3
"""Per-device gaps (>thr us) in a graph-level nsys trace, and the cudaGraphLaunch calls overlapping them, with the
device each launch went to. usage: gl.py TRACE.sqlite [thr_us]"""
import sqlite3, sys, bisect, collections, statistics as st
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
thr = float(sys.argv[2]) * 1e3 if len(sys.argv) > 2 else 200e3
S = dict(c.execute("SELECT id, value FROM StringIds"))
gdev = dict(c.execute("SELECT correlationId, deviceId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE start > 0"))
gst = dict(c.execute("SELECT correlationId, start FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE start > 0"))
gex = dict(c.execute("SELECT correlationId, graphExecId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE start > 0"))
tid = c.execute("SELECT globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME GROUP BY globalTid ORDER BY count(*) DESC LIMIT 1").fetchone()[0]
rt = c.execute("SELECT start, end, nameId, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid=? ORDER BY start", (tid,)).fetchall()
rs = [r[0] for r in rt]
nm = [S[r[2]].split('_v')[0] for r in rt]
L = [(r[0], r[1], gdev.get(r[3], -1), gst.get(r[3], 0), gex.get(r[3], -1)) for r, n in zip(rt, nm) if n == 'cudaGraphLaunch']
print('launches: dev0 %d mean %.1f us, dev1 %d mean %.1f us' % (
    sum(1 for l in L if l[2] == 0), st.mean([(l[1]-l[0])/1e3 for l in L if l[2] == 0]),
    sum(1 for l in L if l[2] == 1), st.mean([(l[1]-l[0])/1e3 for l in L if l[2] == 1])))
# launch -> graph start latency per device
for d in (0, 1):
    lat = [(l[3] - l[1]) / 1e3 for l in L if l[2] == d and l[3] > 0]
    print('dev%d graph start minus launch end: median %.1f us' % (d, st.median(lat)))
t0, t1 = c.execute("SELECT min(start), max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
for d in (0, 1):
    ev = c.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=? AND start>=? AND end<=? UNION ALL "
                   "SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (d, t0, t1, d)).fetchall()
    ev.sort(); U = []
    for s, e in ev:
        if U and s <= U[-1][1]: U[-1][1] = max(U[-1][1], e)
        else: U.append([s, e])
    gaps = [(U[i-1][1], U[i][0]) for i in range(1, len(U)) if U[i][0] - U[i-1][1] > thr]
    tot = sum(b - a for a, b in gaps)
    agg = collections.Counter(); kinds = collections.Counter(); kt = collections.Counter()
    for a, b in gaps:
        i = max(0, bisect.bisect_left(rs, a) - 3)
        seq = []
        while i < len(rt) and rt[i][0] < b:
            ov = min(rt[i][1], b) - max(rt[i][0], a)
            if ov > 0 and nm[i] == 'cudaGraphLaunch':
                dv = gdev.get(rt[i][3], -1)
                agg['launch dev%d' % dv] += ov
                seq.append(dv)
            i += 1
        key = ''.join(map(str, seq))[-4:]
        kinds[key] += 1; kt[key] += b - a
    n = 159
    print('GPU%d gaps>%.0fus: %d, %.0f us/step' % (d, thr/1e3, len(gaps), tot / n / 1e3))
    print('   launch time inside gaps per step: ' + ', '.join('%s %.1f us' % (k, v / n / 1e3) for k, v in agg.items()))
    print('   launch sequence (last 4 devs) in gap: ' + ', '.join('[%s] n=%d %.0f us/step' % (k, kinds[k], kt[k]/n/1e3) for k, _ in kinds.most_common(8)))
