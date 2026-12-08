#!/usr/bin/env python3
"""GPU1 gaps > thr: the host calls from the last dev0-graph-start before the gap end, durations of the launches.
usage: gl2.py TRACE.sqlite thr_us n_print"""
import sqlite3, sys, bisect, collections, statistics as st
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
thr = float(sys.argv[2]) * 1e3; npr = int(sys.argv[3])
S = dict(c.execute("SELECT id, value FROM StringIds"))
G = {r[0]: r[1:] for r in c.execute("SELECT correlationId, deviceId, start, end, graphExecId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE start > 0")}
tid = c.execute("SELECT globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME GROUP BY globalTid ORDER BY count(*) DESC LIMIT 1").fetchone()[0]
rt = c.execute("SELECT start, end, nameId, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid=? ORDER BY start", (tid,)).fetchall()
rs = [r[0] for r in rt]; nm = [S[r[2]].split('_v')[0] for r in rt]
t0, t1 = c.execute("SELECT min(start), max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
def union(d):
    ev = c.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=? AND start>=? AND end<=? UNION ALL "
                   "SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (d, t0, t1, d)).fetchall()
    ev.sort(); U = []
    for s, e in ev:
        if U and s <= U[-1][1]: U[-1][1] = max(U[-1][1], e)
        else: U.append([s, e])
    return U
U1 = union(1); U0 = union(0)
gaps = [(U1[i-1][1], U1[i][0]) for i in range(1, len(U1)) if U1[i][0] - U1[i-1][1] > thr]
# per gap: the dev1 launch that ends it (last launch to dev1 starting before gap end), the dev0 launch before it
first_d0 = []; between = []; d1l = []; d1start_after = []; gap0end_vs = []
pc = 0
for a, b in gaps:
    i = bisect.bisect_left(rs, b) - 1
    while i > 0 and not (nm[i] == 'cudaGraphLaunch' and G.get(rt[i][3], (-1,))[0] == 1): i -= 1
    j = i - 1
    while j > 0 and not (nm[j] == 'cudaGraphLaunch' and G.get(rt[j][3], (-1,))[0] == 0): j -= 1
    if rt[j][0] < a - 2e6: continue
    first_d0.append(rt[j][1] - rt[j][0]); between.append(rt[i][0] - rt[j][1]); d1l.append(rt[i][1] - rt[i][0])
    g1 = G[rt[i][3]]; g0 = G[rt[j][3]]
    d1start_after.append(g1[1] - g0[1])
    if pc < npr:
        pc += 1
        print('--- gap %.0f us; dev0 launch at %+.0f (dur %.0f, graph start %+.0f), dev1 launch at %+.0f (dur %.0f, graph start %+.0f)' % (
            (b-a)/1e3, (rt[j][0]-a)/1e3, (rt[j][1]-rt[j][0])/1e3, (g0[1]-a)/1e3, (rt[i][0]-a)/1e3, (rt[i][1]-rt[i][0])/1e3, (g1[1]-a)/1e3))
        k = bisect.bisect_left(rs, a) - 2
        while k < len(rt) and rt[k][0] < b + 20e3:
            ex = ''
            if nm[k] == 'cudaGraphLaunch': ex = ' dev%d exec%d' % (G[rt[k][3]][0], G[rt[k][3]][3])
            print('   %+8.1f %7.1f %s%s' % ((rt[k][0]-a)/1e3, (rt[k][1]-rt[k][0])/1e3, nm[k], ex)); k += 1
m = lambda v: '%.1f/%.1f' % (st.mean(v)/1e3, st.median(v)/1e3)
print('gaps %d: dev0 launch dur %s, dev0-end -> dev1-launch %s, dev1 launch dur %s, dev1 graph start - dev0 graph start %s (mean/median us)' % (
    len(first_d0), m(first_d0), m(between), m(d1l), m(d1start_after)))
