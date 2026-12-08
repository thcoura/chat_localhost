#!/usr/bin/env python3
"""prefill_kernels.py <sqlite>: kernel time per GPU over the whole trace (prefill-only run), top kernels and idle share."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1])
S = dict(db.execute("select id, value from StringIds"))
K = [(d, s, e, S.get(n, str(n))) for d, s, e, n in db.execute("select deviceId,start,end,demangledName from CUPTI_ACTIVITY_KIND_KERNEL")]
t0 = min(s for _, s, _, n in K if "mul_mat" in n); t1 = max(e for *_, e, _ in K)
print(f"window {(t1-t0)/1e9:.2f} s")
for dev in sorted(set(k[0] for k in K)):
    tot = collections.Counter(); cnt = collections.Counter()
    for d, s, e, n in K:
        if d == dev and s >= t0:
            key = n.split("(")[0][:100]; tot[key] += e - s; cnt[key] += 1
    busy = sum(tot.values())
    print(f"GPU{dev}: busy {busy/1e9:.2f} s ({100*busy/(t1-t0):.0f}%)")
    for key, v in tot.most_common(12):
        print(f"   {v/1e9:6.2f} s  n={cnt[key]:6d}  {key}")
