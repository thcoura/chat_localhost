#!/usr/bin/env python3
"""Host calls between the end of the last long (>100 us) sync and the first dev0 graph launch after it, for the decode
that follows each long sync; the sizes of the H2D copies in order (one sample), and the average count.
usage: gl5.py TRACE.sqlite"""
import sqlite3, sys, collections, statistics as st
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
S = dict(c.execute("select id,value from StringIds"))
G = {r[0]: r[1:] for r in c.execute("select correlationId,deviceId,graphExecId from CUPTI_ACTIVITY_KIND_GRAPH_TRACE where start>0")}
M = {r[0]: r[1:] for r in c.execute("select correlationId,bytes,copyKind,deviceId from CUPTI_ACTIVITY_KIND_MEMCPY")}
tid = c.execute("select globalTid from CUPTI_ACTIVITY_KIND_RUNTIME group by globalTid order by count(*) desc limit 1").fetchone()[0]
rt = c.execute("select start,end,nameId,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where globalTid=? order by start", (tid,)).fetchall()
nm = [S[r[2]].split('_v')[0] for r in rt]
res = collections.defaultdict(list)
i = 0
while i < len(rt):
    if nm[i] in ('cudaStreamSynchronize', 'cudaEventSynchronize') and rt[i][1] - rt[i][0] > 100000:
        j = i + 1
        while j < len(rt) and not (nm[j] == 'cudaGraphLaunch' and G.get(rt[j][3], (-1,))[0] == 0): j += 1
        if j >= len(rt): break
        cps = [M[rt[q][3]] for q in range(i+1, j) if nm[q] == 'cudaMemcpyAsync' and rt[q][3] in M]
        h2d = [m[0] for m in cps if m[2] == 0 and m[1] in (1, 10)]
        syn = sum(1 for q in range(i+1, j) if nm[q] in ('cudaStreamSynchronize', 'cudaEventSynchronize'))
        res[(rt[i][1]-rt[i][0] > 2e6, len(h2d))].append(((rt[j][0] - rt[i][1]) / 1e3, h2d, syn, sum(rt[q][1]-rt[q][0] for q in range(i+1, j) if nm[q]=='cudaMemcpyAsync')/1e3))
        i = j
    i += 1
for k, v in sorted(res.items(), key=lambda x: -len(x[1]))[:6]:
    print('after %s sync, %d H2D copies to dev0: n=%d, sync end -> launch mean %.0f us, syncs %.1f, memcpy call time %.0f us; sizes %s' % (
        'target-wait' if k[0] else 'short', k[1], len(v), st.mean(x[0] for x in v), st.mean(x[2] for x in v), st.mean(x[3] for x in v), v[len(v)//2][1]))
