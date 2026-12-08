#!/usr/bin/env python3
"""pp_analyze.py <profile.sqlite> [top_n]: prefill breakdown of one nsys collection window of the tensor split.
Per GPU: union of kernel intervals (busy), idle split by gap size, kernel time by name; memcpy by kind (bytes, rate,
share of the window); host CUDA API time. The window is the span between the first and last kernel."""
import sqlite3, sys, collections
db = sys.argv[1]; TOP = int(sys.argv[2]) if len(sys.argv) > 2 else 16
c = sqlite3.connect(db)
names = {r[0]: r[1] for r in c.execute("select id, value from StringIds")}
t0, t1 = c.execute("select min(start), max(end) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
W = (t1 - t0) / 1e6
print(f"window {W:.0f} ms")
for dev in (0, 1):
    rows = c.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? order by start", (dev,)).fetchall()
    busy = 0; last = None; lastn = None; gaps = [0, 0, 0]; big = collections.Counter(); bigc = collections.Counter()
    for s, e, n in rows:
        if last is not None and s > last:
            g = s - last
            if g < 5000: gaps[0] += g
            elif g < 50000: gaps[1] += g
            else:
                k = (names[lastn][:30], names[n][:30]); big[k] += g; bigc[k] += 1; gaps[2] += g
        busy += (e - s) if last is None or s >= last else max(0, e - last)
        if last is None or e > last: last = e; lastn = n
    print(f"== GPU{dev}: kernels {len(rows)}  busy {busy/1e6/W*100:.1f}%  idle <5us {gaps[0]/1e6/W*100:.1f}%  5-50us {gaps[1]/1e6/W*100:.1f}%  >50us {gaps[2]/1e6/W*100:.1f}%")
    for k, v in big.most_common(6):
        print(f"   gap {v/1e6:7.1f} ms n={bigc[k]:4d} avg {v/bigc[k]/1e3:6.0f} us  after {k[0]:30s} before {k[1]}")
    agg = collections.defaultdict(lambda: [0, 0])
    for s, e, n in rows:
        a = agg[names[n]]; a[0] += e - s; a[1] += 1
    tot = sum(v[0] for v in agg.values())
    print(f"   kernel time (sum, streams may overlap) {tot/1e6:.0f} ms = {tot/1e6/W*100:.0f}% of window; top:")
    for n, (t, k) in sorted(agg.items(), key=lambda x: -x[1][0])[:TOP]:
        print(f"   {t/1e6:7.1f} ms {100*t/tot:5.1f}%  n={k:6d} avg {t/k/1e3:8.1f} us  {n[:64]}")
kind = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}
print("== memcpy:")
for d, k, n, b, t in c.execute("select deviceId, copyKind, count(*), sum(bytes), sum(end-start) from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and end<=? group by 1,2", (t0, t1)):
    print(f"   dev{d} {kind.get(k, k)} n={n:6d} avg {b/n/1e3:8.0f} KB  avg {t/n/1e3:6.0f} us  {b/(t/1e9)/1e9:6.2f} GB/s  total {b/1e9:.2f} GB  busy {t/1e6/W*100:.0f}% of window")
print("== host CUDA API:")
for nid, t, k in c.execute("select nameId, sum(end-start), count(*) from CUPTI_ACTIVITY_KIND_RUNTIME where start>=? and end<=? group by nameId order by 2 desc limit 8", (t0, t1)):
    print(f"   {t/1e6:8.1f} ms n={k:7d} avg {t/k/1e3:7.1f} us  {names.get(nid, '?')[:50]}")
