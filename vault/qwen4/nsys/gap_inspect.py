#!/usr/bin/env python3
"""gap_inspect.py trace.sqlite [min_gap_us=500] [n=3] [skip=20] [dev=0] [after=name]: what happens during the long idle gaps of a GPU?
For n gaps (after skipping some): the host API calls, the copies and the kernels of the other device that overlap."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); c = db.cursor()
ming = float(sys.argv[2])*1e3 if len(sys.argv) > 2 else 5e5; n = int(sys.argv[3]) if len(sys.argv) > 3 else 3; skip = int(sys.argv[4]) if len(sys.argv) > 4 else 20
dev = int(sys.argv[5]) if len(sys.argv) > 5 else 0; after = sys.argv[6] if len(sys.argv) > 6 else None
S = dict(c.execute("SELECT id, value FROM StringIds"))
k0 = c.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=? ORDER BY start", (dev,)).fetchall()
gaps = []; last = None; lastn = None
for s, e, nm in k0:
    if last is not None and s - last >= ming and (after is None or after in S.get(lastn, "?")): gaps.append((last, s, S.get(lastn, "?"), S.get(nm, "?")))
    if last is None or e > last: last = e; lastn = nm
print(f"gaps >= {ming/1e3:.0f} us on GPU{dev}: {len(gaps)}")
for g0, g1, a, b in gaps[skip:skip+n]:
    print(f"--- gap {(g1-g0)/1e3:.0f} us  after {a}  before {b}")
    rt = c.execute("SELECT start, end, nameId, globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE end > ? AND start < ? ORDER BY start", (g0, g1)).fetchall()
    agg = collections.defaultdict(lambda: [0, 0])
    for s, e, nm, tid in rt:
        key = (S.get(nm, "?").split("_v")[0], tid & 0xFFFFFF); agg[key][0] += 1; agg[key][1] += min(e, g1) - max(s, g0)
    for key, (cnt, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:8]:
        print(f"    host {key[0]:28s} tid {key[1]:8d} n={cnt:4d} {t/1e3:8.0f} us inside the gap")
    longest = sorted(rt, key=lambda r: -(min(r[1], g1) - max(r[0], g0)))[:3]
    for s, e, nm, tid in longest:
        print(f"    longest call: {S.get(nm,'?').split('_v')[0]} {(e-s)/1e3:.0f} us, starts {(s-g0)/1e3:+.0f} us from the gap start")
    mc = c.execute("SELECT deviceId, copyKind, bytes, start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE end > ? AND start < ? ORDER BY start", (g0, g1)).fetchall()
    for d, k, by, s, e in mc[:12]:
        print(f"    copy dev{d} kind {k} {by/1e3:8.1f} KB {(e-s)/1e3:6.0f} us at {(s-g0)/1e3:+.0f} us")
    k1 = c.execute("SELECT shortName, start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=? AND end > ? AND start < ?", (1 - dev, g0, g1)).fetchall()
    cnt = collections.Counter(S.get(nm, "?") for nm, s, e in k1); busy = sum(min(e, g1) - max(s, g0) for nm, s, e in k1)
    print(f"    other GPU kernels in the gap: {len(k1)} ({busy/1e3:.0f} us): {cnt.most_common(6)}")
