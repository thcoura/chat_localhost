import sqlite3, sys
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
S = dict(c.execute("SELECT id, value FROM StringIds"))
d = 0
k = c.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId = ? ORDER BY start", (d,)).fetchall()
t0 = k[0][0]
g = c.execute("SELECT start, end, graphExecId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId = ?", (d,)).fetchall()
m = c.execute("SELECT start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId = ?", (d,)).fetchall()
ev = [(s, e, 'G%d' % x) for s, e, x in g] + [(s, e, 'K:' + S[n][:30]) for s, e, n in k] + [(s, e, 'M%d:%d' % (ck, b)) for s, e, ck, b in m]
ev.sort()
T0 = t0 + int(float(sys.argv[2]) * 1e6); T1 = T0 + int(float(sys.argv[3]) * 1e6)
last = None; run = []
for s, e, n in ev:
    if s < T0 or s > T1: 
        continue
    if last is not None and s - last > 20000:
        if run: print('   [%d events: %s ... %s] span %.0f us' % (len(run), run[0][2], run[-1][2], (run[-1][1]-run[0][0])/1e3))
        run = []
        print('%9.3f ms GAP %6.0f us' % ((last - t0)/1e6, (s - last)/1e3))
    run.append((s, e, n))
    last = e if last is None else max(last, e)
if run: print('   [%d events]' % len(run))
