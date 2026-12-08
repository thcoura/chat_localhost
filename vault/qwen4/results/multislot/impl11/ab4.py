import sqlite3, sys, bisect
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
d = 0
t0, t1 = c.execute("SELECT min(start), max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (d,)).fetchone()
ev = c.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=? AND start>=? AND end<=? UNION ALL SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (d,t0,t1,d)).fetchall()
ev.sort(); U = []
for s, e in ev:
    if U and s <= U[-1][1]: U[-1][1] = max(U[-1][1], e)
    else: U.append([s, e])
X = [r[0] for r in c.execute("SELECT end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=? AND copyKind=2 AND bytes=131072 ORDER BY start", (d,))]
for x in X[5:12]:
    print('--- anchor %.3f' % ((x - t0)/1e6))
    # list busy segments merged by gap<=10us in [x-2.5ms, x+1ms]
    segs = []
    for s, e in U:
        if e < x - 2500000 or s > x + 900000: continue
        if segs and s - segs[-1][1] <= 10000: segs[-1][1] = e
        else: segs.append([s, e])
    prev = None
    for s, e in segs:
        if prev: print('      idle %6.0f' % ((s - prev)/1e3))
        print('  busy %.3f-%.3f (%6.0f us)' % ((s-t0)/1e6, (e-t0)/1e6, (e-s)/1e3)); prev = e
