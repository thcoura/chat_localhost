import sqlite3, sys, bisect, collections
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True)
c = db.cursor()
S = dict(c.execute("SELECT id, value FROM StringIds"))
tid = c.execute("SELECT globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME GROUP BY globalTid ORDER BY count(*) DESC LIMIT 1").fetchone()[0]
rt = c.execute("SELECT start, end, nameId, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid = ? ORDER BY start", (tid,)).fetchall()
rs = [r[0] for r in rt]
d = int(sys.argv[2]) if len(sys.argv) > 2 else 0
k = c.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId = ? ORDER BY start", (d,)).fetchall()
t0, t1 = k[0][0], max(e for s, e in k)
g = c.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId = ? AND start >= ? AND end <= ?", (d, t0, t1)).fetchall()
m = c.execute("SELECT start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId = ? ORDER BY start", (d,)).fetchall()
ev = sorted(g + k + [(s, e) for s, e, ck, b in m])
gaps = []; last = None; segstart = ev[0][0]
for s, e in ev:
    if last is not None and s - last > 200000:
        gaps.append((last, s, segstart)); segstart = s
    last = e if last is None else max(last, e)
# for each gap: busy span before (since previous gap end), runtime calls inside
out = []
for i, (a, b, ss) in enumerate(gaps):
    span_before = (a - ss) / 1e3
    span_after = ((gaps[i + 1][0] if i + 1 < len(gaps) else last) - b) / 1e3
    calls = collections.Counter(); covt = collections.Counter()
    for s, e, nm, cid in rt[max(0, bisect.bisect_left(rs, a) - 50):]:
        if s >= b: break
        ov = min(e, b) - max(s, a)
        if ov > 0:
            n = S.get(nm, '?').split('_v')[0]; calls[n] += 1; covt[n] += ov
    nocall = (b - a) - sum(covt.values())
    out.append((span_before, (b - a) / 1e3, span_after, nocall / 1e3, dict(calls), {x: round(y / 1e3) for x, y in covt.items()}))
for o in out[:40]:
    print('before %7.0f  gap %6.0f  after %7.0f  nocall %5.0f  %s %s' % (o[0], o[1], o[2], o[3], o[4], o[5]))
