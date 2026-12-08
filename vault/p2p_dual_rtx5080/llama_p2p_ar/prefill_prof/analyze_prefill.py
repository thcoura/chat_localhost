#!/usr/bin/env python3
"""analyze_prefill.py <nsys.sqlite>: last timed prefill window per GPU (last active burst, gap > 50 ms splits
bursts), kernel time by name and by category, busy fraction (union of kernel+memcpy intervals), memcpy totals."""
import sqlite3, sys, re, collections
db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("select id, value from StringIds"))
K = db.execute("select deviceId, start, end, coalesce(demangledName, shortName) from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
try: C = db.execute("select deviceId, start, end, bytes, copyKind, srcDeviceId, dstDeviceId from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
except Exception: C = []
def cat(n):
    n = n.lower()
    for k, pat in [("allreduce", "ar_kernel|allreduce|nccl"), ("flash_attn", "flash_attn"),
                   ("matmul", "mul_mat|mmq|gemm|cutlass|cublas|mma|dequantize|quantize_q8|quantize_mmq|convert_unary|k_get_rows"),
                   ("delta/ssm/conv", "gated_delta|delta|ssm|conv"), ("norm", "norm"), ("rope", "rope"),
                   ("elementwise", "add|mul|scale|silu|sigmoid|softplus|glu|unary|exp|cpy|concat|set_rows|get_rows|sum")]:
        if re.search(pat, n): return k
    return "other"
for dev in sorted(set(k[0] for k in K)):
    ev = sorted([(s, e, names.get(n, n) if isinstance(n, int) else n) for d, s, e, n in K if d == dev])
    # bursts
    bursts, cur = [], [ev[0]]
    for x in ev[1:]:
        if x[0] - cur[-1][1] > 50e6: bursts.append(cur); cur = [x]
        else: cur.append(x)
    bursts.append(cur)
    b = max(bursts[-3:], key=lambda bb: bb[-1][1]-bb[0][0]) if False else bursts[-1]
    t0, t1 = b[0][0], max(x[1] for x in b)
    win = (t1 - t0) / 1e6
    iv = [(s, e) for s, e, _ in b] + [(s, e) for d, s, e, *_ in C if d == dev and s >= t0 and e <= t1]
    iv.sort(); busy = 0; cs, ce = iv[0]
    for s, e in iv[1:]:
        if s > ce: busy += ce - cs; cs, ce = s, e
        else: ce = max(ce, e)
    busy += ce - cs
    bycat = collections.Counter(); byname = collections.Counter(); cnt = collections.Counter()
    for s, e, n in b: bycat[cat(n)] += e - s; byname[n[:90]] += e - s; cnt[n[:90]] += 1
    ksum = sum(bycat.values())
    print(f"\n=== GPU{dev}: bursts={len(bursts)} window={win:.1f} ms kernels={len(b)} kernel_sum={ksum/1e6:.1f} ms busy(union)={busy/1e6:.1f} ms ({100*busy/(t1-t0):.1f}%) idle={win-busy/1e6:.1f} ms")
    for k, v in bycat.most_common(): print(f"  {k:16s} {v/1e6:8.1f} ms {100*v/(t1-t0):5.1f}% of window")
    print("  top kernels:")
    for n, v in byname.most_common(12): print(f"    {v/1e6:7.1f} ms  n={cnt[n]:6d}  {n}")
    mc = collections.Counter(); mb = collections.Counter()
    for d, s, e, by, kind, sd, dd in C:
        if d == dev and s >= t0 and e <= t1: mc[kind] += e - s; mb[kind] += by
    for kind in mc: print(f"  memcpy kind={kind}: {mc[kind]/1e6:.1f} ms {mb[kind]/1e9:.2f} GB")
