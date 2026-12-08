import sqlite3, sys
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
S = dict(c.execute("SELECT id, value FROM StringIds"))
k0 = c.execute("SELECT min(start) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId = 0").fetchone()[0]
T0 = k0 + int(float(sys.argv[2]) * 1e6); T1 = T0 + int(float(sys.argv[3]) * 1e6)
thr = float(sys.argv[4]) * 1e3 if len(sys.argv) > 4 else 15e3
tid = c.execute("SELECT globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME GROUP BY globalTid ORDER BY count(*) DESC LIMIT 1").fetchone()[0]
rt = c.execute("SELECT start,end,nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid=? AND start BETWEEN ? AND ? ORDER BY start", (tid, T0, T1)).fetchall()
# device busy intervals on GPU0
ev = c.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=0 AND start BETWEEN ? AND ? UNION ALL SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=0 AND start BETWEEN ? AND ? UNION ALL SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=0 AND start BETWEEN ? AND ?", (T0,T1,T0,T1,T0,T1)).fetchall()
ev.sort()
def busy(a, b):
    t = 0
    for s, e in ev:
        if e <= a: continue
        if s >= b: break
        t += min(e, b) - max(s, a)
    return t
last = None; lastn = None; cnt = collections = {}
import collections as C
run = C.Counter(); runstart = rt[0][0]
for s, e, n in rt:
    nm = S[n].split('_v')[0]
    if last is not None and s - last > thr:
        print('%9.3f  calls since %.3f: %s' % ((last - k0)/1e6, (runstart-k0)/1e6, dict(run)))
        print('%9.3f  HOST NOCALL %6.0f us   gpu0 busy in it %5.0f us   next=%s' % ((last - k0)/1e6, (s-last)/1e3, busy(last, s)/1e3, nm))
        run = C.Counter(); runstart = s
    run[nm] += 1
    last = e if last is None else max(last, e)
print('%9.3f  calls since %.3f: %s' % ((last - k0)/1e6, (runstart-k0)/1e6, dict(run)))
