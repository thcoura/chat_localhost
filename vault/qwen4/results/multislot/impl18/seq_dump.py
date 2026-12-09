import sqlite3, sys, collections
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
S = dict(c.execute("SELECT id, value FROM StringIds"))
dev = int(sys.argv[2]); n = int(sys.argv[3])
rows = c.execute("SELECT start, end, shortName, gridX, gridY, graphId, correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=? ORDER BY start", (dev,)).fetchall()
# group consecutive kernels by correlationId (one graph launch or one plain launch)
groups = []
for r in rows:
    if groups and groups[-1][0] == r[6]:
        groups[-1][1].append(r)
    else:
        groups.append((r[6], [r]))
# start at the first target indexer
i0 = next(i for i, g in enumerate(groups) if any(S[k[2]].startswith('lightning') and k[3] > 1000 for k in g[1]))
for cid, g in groups[max(0, i0 - 5):max(0, i0 - 5) + n]:
    names = collections.Counter(S[k[2]].split('<')[0][:22] for k in g)
    li = [(k[3], k[4]) for k in g if S[k[2]].startswith('lightning')]
    print('%8.3f ms gid %5s nk %3d dur %7.1f us li %s %s' % ((g[0][0] - rows[0][0]) / 1e6, g[0][5], len(g), (g[-1][1] - g[0][0]) / 1e3, li, ' '.join('%s:%d' % kv for kv in names.most_common(4))))
