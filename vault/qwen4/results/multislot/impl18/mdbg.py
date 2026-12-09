import sqlite3, sys, collections, statistics
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
S = dict(c.execute("SELECT id, value FROM StringIds"))
dev = 1
gids = [int(x) for x in sys.argv[2:]]
for g in gids:
    rows = c.execute("SELECT correlationId, start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=? AND graphId=? ORDER BY start", (dev, g)).fetchall()
    by = collections.defaultdict(list)
    for r in rows: by[r[0]].append(r)
    ks = sum(e - s for _, s, e, _ in rows) / len(by) / 1e3
    sp = statistics.median([(max(r[2] for r in v) - min(r[1] for r in v)) / 1e3 for v in by.values()])
    print(g, 'launches', len(by), 'kernel sum/launch %.1f us, median span %.1f us' % (ks, sp))
