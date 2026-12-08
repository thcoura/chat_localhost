#!/usr/bin/env python3
"""lat_analyze.py <profile.sqlite> [tok_per_s]: decode latency breakdown of a tensor-split profile (last ~1 s).
Per GPU: busy/idle (small <5 us, mid 5-50 us, big >50 us gaps with their neighbours), kernel time and count by name,
all-reduce kernel time, CUDA API time on the host."""
import sqlite3, sys, collections

db = sys.argv[1]
c = sqlite3.connect(db)
names = {r[0]: r[1] for r in c.execute("select id, value from StringIds")}
tend = c.execute("select max(end) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
t1 = tend - int(0.05e9)
t0 = t1 - int(1.0e9)
W = (t1 - t0) / 1e6  # ms

for dev in (0, 1):
    rows = c.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? and start>=? and end<=? order by start",
                     (dev, t0, t1)).fetchall()
    busy = 0; last = None; lastn = None
    gaps = [0, 0, 0]; big = collections.Counter(); bigc = collections.Counter()
    for s, e, n in rows:
        if last is not None and s > last:
            g = s - last
            if g < 5000: gaps[0] += g
            elif g < 50000: gaps[1] += g
            else:
                k = (names[lastn][:26], names[n][:26]); big[k] += g; bigc[k] += 1
                gaps[2] += g
        busy += (e - s) if last is None or s >= last else max(0, e - last)
        if last is None or e > last:
            last = e; lastn = n
    print(f"== GPU{dev}: kernels {len(rows)}  busy {busy/1e6/W*100:.0f}%  idle small {gaps[0]/1e6/W*100:.0f}% mid {gaps[1]/1e6/W*100:.0f}% big {gaps[2]/1e6/W*100:.0f}%")
    for k, v in big.most_common(5):
        print(f"   big gap {v/1e6:6.1f} ms n={bigc[k]:3d} avg {v/bigc[k]/1e3:5.0f} us  after {k[0]:26s} before {k[1]}")
    agg = collections.defaultdict(lambda: [0, 0])
    for s, e, n in rows:
        a = agg[names[n]]; a[0] += e - s; a[1] += 1
    tot = sum(v[0] for v in agg.values())
    print(f"   kernel time {tot/1e6:.0f} ms; top by time:")
    for n, (t, k) in sorted(agg.items(), key=lambda x: -x[1][0])[:14]:
        print(f"   {t/1e6:6.1f} ms {100*t/tot:4.1f}%  n={k:6d} avg {t/k/1e3:6.2f} us  {n[:60]}")

# host CUDA API
api = c.execute("select nameId, sum(end-start), count(*) from CUPTI_ACTIVITY_KIND_RUNTIME where start>=? and end<=? group by nameId order by 2 desc limit 10",
                (t0, t1)).fetchall()
print("== host CUDA API (all threads, 1 s):")
for nid, t, k in api:
    print(f"   {t/1e6:7.1f} ms n={k:6d} avg {t/k/1e3:6.1f} us  {names.get(nid, '?')[:50]}")
