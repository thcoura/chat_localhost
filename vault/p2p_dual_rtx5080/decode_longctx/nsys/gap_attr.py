#!/usr/bin/env python3
"""gap_attr.py <sqlite>: idle gaps on each GPU during the last request, bucketed by size and attributed to bordering kernels
and to host runtime calls (sync/memcpy) overlapping the gap."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); S = dict(db.execute("select id, value from StringIds"))
K = sorted((s, e, d, S.get(n, "")[:60]) for d, s, e, n in db.execute("select deviceId,start,end,demangledName from CUPTI_ACTIVITY_KIND_KERNEL"))
K0 = [k for k in K if k[2] == 0]; t_last = K0[0][0]; ce = K0[0][1]
for s, e, d, n in K0[1:]:
    if s - ce > 1e9: t_last = s
    ce = max(ce, e)
T = [k for k in K if k[0] >= t_last]; t1 = max(k[1] for k in T)
print(f"window {(t1-t_last)/1e9:.3f} s")
R = sorted((s, e, S.get(n, "")) for s, e, n in db.execute("select start,end,nameId from CUPTI_ACTIVITY_KIND_RUNTIME where start>=?", (t_last,)))
M = sorted((s, e, d, b, k) for s, e, d, b, k in db.execute("select start,end,deviceId,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY where start>=?", (t_last,)))
# kernel density timeline: find where prefill ends (decode: many small gaps) -> report by 0.5 s windows
for dev in (0, 1):
    iv = [(s, e, n) for s, e, d, n in T if d == dev]
    gaps = []; ce = iv[0][1]; prev = iv[0][2]
    for s, e, n in iv[1:]:
        if s > ce: gaps.append((s - ce, ce, s, prev, n))
        if e > ce: ce = e; prev = n
    tot = sum(g[0] for g in gaps) / 1e9
    b = collections.Counter(); bn = collections.Counter()
    for g, *_ in gaps:
        k = "<10us" if g < 1e4 else "10-100us" if g < 1e5 else "0.1-1ms" if g < 1e6 else "1-10ms" if g < 1e7 else ">10ms"
        b[k] += g / 1e9; bn[k] += 1
    print(f"GPU{dev} gaps total {tot:.3f} s n={len(gaps)} | " + "  ".join(f"{k}: {b[k]:.3f}s/{bn[k]}" for k in ("<10us","10-100us","0.1-1ms","1-10ms",">10ms")))
    # timeline of idle per 0.25 s
    tl = collections.Counter()
    for g, a, z, p, n in gaps: tl[int((a - t_last) / 2.5e8)] += g / 1e9
    print("  idle per 0.25s slot:", " ".join(f"{tl[i]*1000:.0f}" for i in range(int((t1 - t_last) / 2.5e8) + 1)))
    pairs = collections.Counter(); pn = collections.Counter()
    for g, a, z, p, n in gaps:
        if g >= 1e5: pairs[(p[:40], n[:40])] += g / 1e9; pn[(p[:40], n[:40])] += 1
    for (p, n), v in pairs.most_common(8): print(f"  {v*1000:7.1f} ms n={pn[(p,n)]:4d}  {p} -> {n}")
    # host calls overlapping big gaps
    hc = collections.Counter()
    for g, a, z, p, n in gaps:
        if g < 1e5: continue
        for s, e, nm in R:
            if s > z: break
            if e > a: hc[nm.split("_v")[0]] += (min(e, z) - max(s, a)) / 1e9
    print("  host calls during gaps>=100us:", "  ".join(f"{k} {v*1000:.0f}ms" for k, v in hc.most_common(6)))
