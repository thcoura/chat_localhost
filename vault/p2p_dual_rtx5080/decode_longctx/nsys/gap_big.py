#!/usr/bin/env python3
"""gap_big.py <sqlite>: list GPU0 gaps >=1 ms in the last request with host runtime calls inside, plus AR gap detail."""
import sqlite3, sys, collections, statistics
db = sqlite3.connect(sys.argv[1]); S = dict(db.execute("select id, value from StringIds"))
K = sorted((s, e, d, S.get(n, "")[:50]) for d, s, e, n in db.execute("select deviceId,start,end,demangledName from CUPTI_ACTIVITY_KIND_KERNEL"))
K0 = [k for k in K if k[2] == 0]; t_last = K0[0][0]; ce = K0[0][1]
for s, e, d, n in K0[1:]:
    if s - ce > 1e9: t_last = s
    ce = max(ce, e)
T = [k for k in K if k[0] >= t_last]
R = sorted((s, e, S.get(n, ""), t) for s, e, n, t in db.execute("select start,end,nameId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME where start>=?", (t_last,)))
M = sorted((s, e, d, b, k, sid) for s, e, d, b, k, sid in db.execute("select start,end,deviceId,bytes,copyKind,streamId from CUPTI_ACTIVITY_KIND_MEMCPY where start>=?", (t_last,)))
iv = [(s, e, n) for s, e, d, n in T if d == 0]; ce = iv[0][1]; prev = iv[0][2]
for s, e, n in iv[1:]:
    if s - ce >= 1e6:
        hc = collections.Counter()
        for a, z, nm, t in R:
            if a > s: break
            if z > ce: hc[nm.split("_v")[0]] += (min(z, s) - max(a, ce)) / 1e6
        mc = [(b, k) for a, z, d, b, k, sid in M if a < s and z > ce]
        print(f"t={(ce-t_last)/1e9:.3f}s gap {(s-ce)/1e6:7.2f} ms  {prev[:30]} -> {n[:30]} | host " + " ".join(f"{k}:{v:.1f}" for k, v in hc.most_common(4)) + f" | memcpy {len(mc)} {sum(b for b,k in mc)/1e6:.1f}MB kinds {set(k for b,k in mc)}")
    if e > ce: ce = e; prev = n
# AR gaps on GPU0: memcpy overlapping them
g = []
ce = iv[0][1]; prev = iv[0][2]
for s, e, n in iv[1:]:
    if s > ce and "ar_q8o" in prev and "ar_q8o" in n and s - ce >= 1e5: g.append((ce, s))
    if e > ce: ce = e; prev = n
d = [(z - a) / 1e3 for a, z in g]
print(f"AR gaps>=100us GPU0: n={len(d)} median {statistics.median(d):.0f} us p90 {sorted(d)[int(.9*len(d))]:.0f} us sum {sum(d)/1e3:.0f} ms")
mb = collections.Counter(); mt = collections.Counter()
for a, z in g[:2000]:
    for s, e, dv, b, k, sid in M:
        if s >= z: break
        if e > a: mb[(dv, k)] += b; mt[(dv, k)] += (min(e, z) - max(s, a)) / 1e6
print("memcpy overlapping AR gaps (dev,kind): " + " ".join(f"{k}:{mb[k]/1e6:.0f}MB/{mt[k]:.0f}ms" for k in mb))
