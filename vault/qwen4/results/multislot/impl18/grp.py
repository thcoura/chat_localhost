import sqlite3, sys
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
S = dict(c.execute("SELECT id, value FROM StringIds"))
for gid in sys.argv[2:]:
    rows = c.execute("SELECT start, end, shortName, gridX, gridY FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=0 AND graphId=? ORDER BY start LIMIT 80", (int(gid),)).fetchall()
    t0 = rows[0][0]
    print('gid', gid, len(rows))
    for s, e, n, gx, gy in rows:
        print('  %7.1f %6.1f %s %d %d' % ((s - t0) / 1e3, (e - s) / 1e3, S[n][:40], gx, gy))
