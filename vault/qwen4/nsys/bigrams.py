#!/usr/bin/env python3
"""bigrams.py trace.sqlite [dev=0] [top=40]: consecutive kernel pairs on one device (by start time): count, mean
duration of each and mean gap between them. Candidates for fusion in the generation, where kernels take ~1-2 us."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); c = db.cursor(); dev = int(sys.argv[2]) if len(sys.argv) > 2 else 0; top = int(sys.argv[3]) if len(sys.argv) > 3 else 40
S = dict(c.execute("SELECT id, value FROM StringIds"))
rows = c.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=? ORDER BY start", (dev,)).fetchall()
W = (rows[-1][1] - rows[0][0])/1e3
bg = collections.defaultdict(lambda: [0, 0, 0, 0])
for (s0, e0, n0), (s1, e1, n1) in zip(rows, rows[1:]):
    g = max(0, s1 - e0)
    if g > 50_000: continue   # host gaps are another matter
    v = bg[(S.get(n0, "?"), S.get(n1, "?"))]; v[0] += 1; v[1] += e0 - s0; v[2] += g; v[3] += e1 - s1
tot = sum(v[2] for v in bg.values())
print(f"dev{dev}: {len(rows)} kernels, window {W/1e3:.0f} ms, gaps <= 50 us sum {tot/1e6:.0f} ms ({tot/1e3/W*100:.1f}% of window)")
print(f"{'first':30s} {'second':30s} {'n':>7s} {'us 1st':>7s} {'gap us':>7s} {'us 2nd':>7s} {'gap+2nd ms':>10s}")
for (a, b), v in sorted(bg.items(), key=lambda x: -(x[1][2] + x[1][3]))[:top]:
    print(f"{a[:30]:30s} {b[:30]:30s} {v[0]:7d} {v[1]/v[0]/1e3:7.2f} {v[2]/v[0]/1e3:7.2f} {v[3]/v[0]/1e3:7.2f} {(v[2]+v[3])/1e6:10.1f}")
