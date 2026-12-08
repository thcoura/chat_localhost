#!/usr/bin/env python3
"""link_union.py trace.sqlite: are the copies on the slow link serialized or concurrent? Per device and copy kind:
sum of durations, union of the intervals, time with 2 or more copies in flight, and by direction (src/dst kind)."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); c = db.cursor()
cols = [r[1] for r in c.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_MEMCPY)")]
print("columns:", cols)
t0, t1 = c.execute("SELECT min(start), max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone(); W = (t1 - t0)/1e6
rows = c.execute("SELECT deviceId, copyKind, srcKind, dstKind, start, end, bytes, streamId FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start").fetchall()
def union(iv):
    u = 0; two = 0; ends = []; last = None
    for s, e in sorted(iv):
        u += (e - s) if last is None or s >= last else max(0, e - last)
        if last is not None and s < last: two += min(e, last) - s
        last = e if last is None else max(last, e)
    return u, two
g = collections.defaultdict(list)
for d, k, sk, dk, s, e, b, st in rows:
    g[(d, k)].append((s, e, b, sk, dk, st))
for key in sorted(g):
    v = g[key]; u, two = union([(s, e) for s, e, *_ in v]); tot = sum(e - s for s, e, *_ in v); by = sum(x[2] for x in v)
    print(f"dev{key[0]} kind {key[1]}: n={len(v)} sum {tot/1e6/W*100:.1f}% union {u/1e6/W*100:.1f}% overlap {two/1e6/W*100:.1f}% of window, {by/1e9:.2f} GB, rate over the union {by/(u/1e9)/1e9:.2f} GB/s, streams {len(set(x[5] for x in v))}")
    big = [x for x in v if x[2] > 1_000_000]
    sub = collections.defaultdict(list)
    for x in big: sub[x[5]].append(x)
    for st in sorted(sub):
        w = sub[st]; print(f"     stream {st}: n={len(w)} avg {sum(x[2] for x in w)/len(w)/1e3:.0f} KB avg {sum(x[1]-x[0] for x in w)/len(w)/1e3:.0f} us  src/dst kinds {collections.Counter((x[3], x[4]) for x in w).most_common(2)}")
# all big copies that touch device 1, whatever the kind
allb = [(s, e) for d, k, sk, dk, s, e, b, st in rows if b > 1_000_000 and d == 1]
u, two = union(allb); print(f"dev1 copies > 1 MB: sum {sum(e-s for s,e in allb)/1e6/W*100:.1f}% union {u/1e6/W*100:.1f}% overlap {two/1e6/W*100:.1f}%")
