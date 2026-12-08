#!/usr/bin/env python3
"""Per-device split of a generation step from a light nsys trace (graph-level tracing): busy time (union), graph
time, all-reduce kernel time split into waiting for the other device and the rest, and what the host was doing in the
gaps over 200 us. usage: nsys_gen_split.py TRACE.sqlite STEP_MS_UNDER_NSYS"""
import sqlite3, sys, bisect, collections
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True)
c = db.cursor()
step = float(sys.argv[2]) * 1e6
S = dict(c.execute("SELECT id, value FROM StringIds"))
arid = [i for i, v in S.items() if v == 'ggml_cuda_ar_kernel']
ar = c.execute("SELECT k.deviceId, k.start, k.end, r.start FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN CUPTI_ACTIVITY_KIND_RUNTIME r "
               "ON r.correlationId = k.correlationId WHERE k.shortName IN (%s) ORDER BY r.start" % ','.join(map(str, arid))).fetchall()
pairs, i = [], 0
while i + 1 < len(ar):
    a, b = ar[i], ar[i + 1]
    if a[0] != b[0] and b[3] - a[3] < 200000:
        pairs.append((a, b) if a[0] == 0 else (b, a))
        i += 2
    else:
        i += 1
de = sorted(abs(p[0][2] - p[1][2]) for p in pairs)
print('AR kernels %d, pairs %d, |end0-end1| median %.1f us p90 %.1f us' % (len(ar), len(pairs), de[len(de) // 2] / 1e3, de[int(.9 * len(de))] / 1e3))
tid = c.execute("SELECT globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME GROUP BY globalTid ORDER BY count(*) DESC LIMIT 1").fetchone()[0]
rt = c.execute("SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid = ? ORDER BY start", (tid,)).fetchall()
rs = [r[0] for r in rt]
for d in (0, 1):
    k = c.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId = ? ORDER BY start", (d,)).fetchall()
    t0, t1 = k[0][0], max(e for s, e, n in k)
    g = c.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId = ? AND start >= ? AND end <= ?", (d, t0, t1)).fetchall()
    nst = (t1 - t0) / step
    wait = sum(min(max(0, p[1 - d][1] - p[d][1]), p[d][2] - p[d][1]) for p in pairs)
    art = sum(p[d][2] - p[d][1] for p in pairs)
    ev = sorted(g + [(s, e) for s, e, n in k])
    busy, last, big, agg = 0, None, 0, collections.Counter()
    for s, e in ev:
        if last is not None and s - last > 200000:
            big += s - last
            cov = 0
            for a, b, nm in rt[max(0, bisect.bisect_left(rs, last) - 50):]:
                if a >= s:
                    break
                ov = min(b, s) - max(a, last)
                if ov > 0:
                    agg[S.get(nm, '?').split('_v')[0]] += ov
                    cov += ov
            agg['host CPU, no CUDA call'] += (s - last) - cov
        busy += (e - s) if last is None or s >= last else max(0, e - last)
        last = e if last is None else max(last, e)
    gt = sum(e - s for s, e in g)
    u = lambda x: x / nst / 1e3
    print('GPU%d per step (us, %.0f steps): busy union %.0f, graphs %.0f, AR kernels %.0f (peer wait %.0f, rest %.0f), gaps>200us %.0f'
          % (d, nst, u(busy), u(gt), u(art), u(wait), u(art - wait), u(big)))
    print('   in the big gaps: ' + ', '.join('%s %.0f' % (n, u(v)) for n, v in agg.most_common(5)))
