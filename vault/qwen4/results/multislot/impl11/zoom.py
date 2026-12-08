import sqlite3, sys
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
S = dict(c.execute("SELECT id, value FROM StringIds"))
d = 0
k0 = c.execute("SELECT min(start) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId = 0").fetchone()[0]
T0 = k0 + int(float(sys.argv[2]) * 1e6); T1 = T0 + int(float(sys.argv[3]) * 1e6)
tid = c.execute("SELECT globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME GROUP BY globalTid ORDER BY count(*) DESC LIMIT 1").fetchone()[0]
rows = []
for s, e, n, cid in c.execute("SELECT start,end,nameId,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid=? AND start BETWEEN ? AND ?", (tid, T0, T1)):
    rows.append((s, e, 'H ' + S[n].split('_v')[0], cid))
for s, e, x, cid in c.execute("SELECT start,end,graphExecId,correlationId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=0 AND start BETWEEN ? AND ?", (T0, T1)):
    rows.append((s, e, '   D0 graph %d' % x, cid))
for s, e, n, cid in c.execute("SELECT start,end,shortName,correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=0 AND start BETWEEN ? AND ?", (T0, T1)):
    rows.append((s, e, '   D0 kern ' + S[n][:40], cid))
for s, e, ck, b, cid in c.execute("SELECT start,end,copyKind,bytes,correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=0 AND start BETWEEN ? AND ?", (T0, T1)):
    rows.append((s, e, '   D0 memcpy k%d %dB' % (ck, b), cid))
rows.sort()
prev = None; collapse = None; cnt = 0
for s, e, n, cid in rows:
    key = n
    if key == collapse:
        cnt += 1; lastrow = (s, e); continue
    if cnt:
        print('           ... x%d more %s until %.3f' % (cnt, collapse, (lastrow[1] - k0) / 1e6)); cnt = 0
    collapse = key
    print('%9.3f %7.1f us  %s  c%d' % ((s - k0) / 1e6, (e - s) / 1e3, n, cid or 0))
if cnt: print('           ... x%d more %s' % (cnt, collapse))
