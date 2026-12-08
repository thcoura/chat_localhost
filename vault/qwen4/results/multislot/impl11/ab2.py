import sqlite3, sys, statistics as st
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
for d in (0, 1):
    t0, t1 = c.execute("SELECT min(start), max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (d,)).fetchone()
    ev = c.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=? AND start>=? AND end<=? UNION ALL SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=? UNION ALL SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=?", (d,t0,t1,d,d)).fetchall()
    ev.sort()
    segs = []; s0, e0 = ev[0]
    for s, e in ev[1:]:
        if s - e0 > 150000:
            segs.append((s0, e0)); s0, e0 = s, e
        else:
            e0 = max(e0, e)
    segs.append((s0, e0))
    def idle(a, b):
        cov = 0; last = a
        for s, e in ev:
            if e <= a: continue
            if s >= b: break
            s = max(s, last); e = min(e, b)
            if e > s: cov += e - s; last = e
        return (b - a) - cov
    lens = [(e - s) / 1e3 for s, e in segs]
    print('GPU%d: %d segments (gap>150us). lengths: %s' % (d, len(segs), ' '.join('%.0f' % x for x in lens[:30])))
