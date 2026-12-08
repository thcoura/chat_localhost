#!/usr/bin/env python3
"""kern_cmp.py a.sqlite steps_a b.sqlite steps_b [dev]: per-kernel us per step in a and b, sorted by growth"""
import sqlite3, sys, collections, re
def load(f, steps, dev):
    c = sqlite3.connect(f).cursor(); S = dict(c.execute("SELECT id, value FROM StringIds").fetchall())
    tot = collections.Counter(); cnt = collections.Counter()
    for s, e, n in c.execute("SELECT start, end, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (dev,)):
        k = re.sub(r"^void ", "", S.get(n, str(n))).split("(")[0][:70]
        tot[k] += (e - s) / 1e3 / steps; cnt[k] += 1 / steps
    return tot, cnt
dev = int(sys.argv[5]) if len(sys.argv) > 5 else 0
a, ca = load(sys.argv[1], float(sys.argv[2]), dev); b, cb = load(sys.argv[3], float(sys.argv[4]), dev)
ks = sorted(set(a) | set(b), key=lambda k: -(b[k] - a[k]))
print(f"GPU{dev}: total us/step {sum(a.values()):.0f} -> {sum(b.values()):.0f} (+{sum(b.values()) - sum(a.values()):.0f})")
print(f"{'N=1 us':>8} {'n':>6} {'N=4 us':>8} {'n':>6} {'delta':>7}  kernel")
for k in ks[:22]:
    print(f"{a[k]:8.1f} {ca[k]:6.1f} {b[k]:8.1f} {cb[k]:6.1f} {b[k] - a[k]:+7.1f}  {k}")
neg = [k for k in ks if b[k] - a[k] < -20]
for k in neg:
    print(f"{a[k]:8.1f} {ca[k]:6.1f} {b[k]:8.1f} {cb[k]:6.1f} {b[k] - a[k]:+7.1f}  {k}")
