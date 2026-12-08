#!/usr/bin/env python3
"""Per decode start that ends a GPU0 gap > thr us: the trailing block of H2D input copies (and syncs) right before the
dev0 launch: count, block duration, and whether the block lies inside the GPU0 gap. usage: upl.py TRACE thr_us"""
import sqlite3, sys, bisect, collections, statistics as st
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
thr = float(sys.argv[2]) * 1e3
S = dict(c.execute("select id,value from StringIds"))
G = {r[0]: r[1:] for r in c.execute("select correlationId,deviceId,graphExecId,start from CUPTI_ACTIVITY_KIND_GRAPH_TRACE where start>0")}
M = {r[0]: r[1:] for r in c.execute("select correlationId,bytes,copyKind,deviceId from CUPTI_ACTIVITY_KIND_MEMCPY")}
tid = c.execute("select globalTid from CUPTI_ACTIVITY_KIND_RUNTIME group by globalTid order by count(*) desc limit 1").fetchone()[0]
rt = c.execute("select start,end,nameId,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where globalTid=? order by start", (tid,)).fetchall()
rs = [r[0] for r in rt]; nm = [S[r[2]].split('_v')[0] for r in rt]
t0, t1 = c.execute("SELECT min(start), max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
for d in (0, 1):
    ev = c.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=? AND start>=? AND end<=? UNION ALL "
                   "SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (d, t0, t1, d)).fetchall()
    ev.sort(); U = []
    for s, e in ev:
        if U and s <= U[-1][1]: U[-1][1] = max(U[-1][1], e)
        else: U.append([s, e])
    R = collections.defaultdict(list)
    for k in range(1, len(U)):
        a, b = U[k-1][1], U[k][0]
        if b - a <= thr: continue
        L = bisect.bisect_left(rs, b) - 1
        while L > 0 and not (nm[L] == 'cudaGraphLaunch' and G.get(rt[L][3], (-1,))[0] == 0): L -= 1
        q = L - 1; n = 0
        while q > 0 and (nm[q] in ('cudaGetDevice', 'cudaSetDevice', 'cudaStreamSynchronize') and rt[q][1]-rt[q][0] < 5000 or
                         (nm[q] == 'cudaMemcpyAsync' and rt[q][3] in M and M[rt[q][3]][1] in (1, 10))):
            if nm[q] == 'cudaMemcpyAsync': n += 1
            q -= 1
        blk0 = rt[q+1][0]
        ex = G[rt[L][3]][1]
        R['target' if n >= 30 else 'draft' if n >= 26 else 'other%d' % n].append((n, rt[L][0] - blk0, max(0, rt[L][0] - max(blk0, a)), b - a))
    for kname, v in sorted(R.items(), key=lambda x: -len(x[1])):
        print('GPU%d %s: n=%d (%.2f/step) copies %.1f, block->launch mean %.0f us, of it inside the gap %.0f us, gap %.0f us; per step inside gaps %.0f us' % (
            d, kname, len(v), len(v)/159, st.mean(x[0] for x in v), st.mean(x[1] for x in v)/1e3, st.mean(x[2] for x in v)/1e3,
            st.mean(x[3] for x in v)/1e3, sum(x[2] for x in v)/159/1e3))
