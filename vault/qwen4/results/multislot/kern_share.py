#!/usr/bin/env python3
"""kern_share.py trace.sqlite STEPS [TOP]: kernel time per device grouped by kernel name (node-level trace,
--cuda-graph-trace=node), as total us per generation step (STEPS = target decode steps inside the window) and share
of the device's kernel time. Use only for kernel time shares: node tracing distorts launch cost and gaps."""
import sqlite3, sys, collections, re
db = sqlite3.connect(sys.argv[1]); c = db.cursor()
S = dict(c.execute("SELECT id, value FROM StringIds").fetchall())
steps = float(sys.argv[2]); top = int(sys.argv[3]) if len(sys.argv) > 3 else 30


def short_tmpl(name):
    # demangled name without the argument list, template arguments shortened
    n = name.split("(")[0] if "(" in name and not name.startswith("void ") else name
    n = re.sub(r"^void ", "", n)
    n = n.split("(")[0]
    return n[:110]


for dev in (0, 1):
    rows = c.execute("SELECT start, end, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (dev,)).fetchall()
    if not rows:
        continue
    t0 = min(r[0] for r in rows); t1 = max(r[1] for r in rows)
    tot = collections.Counter(); cnt = collections.Counter()
    for s, e, n in rows:
        k = short_tmpl(S.get(n, str(n)))
        tot[k] += (e - s) / 1e3; cnt[k] += 1
    T = sum(tot.values())
    print(f"== GPU{dev}: window {(t1 - t0) / 1e9:.3f} s, kernels {len(rows)}, kernel time {T / 1e3:.1f} ms, steps {steps:.0f}, "
          f"kernel time per step {T / steps:.1f} us, kernels per step {len(rows) / steps:.0f}")
    print(f"   {'us/step':>8} {'share':>6} {'n/step':>7} {'us each':>8}  kernel")
    for k, v in tot.most_common(top):
        print(f"   {v / steps:8.1f} {100 * v / T:5.1f}% {cnt[k] / steps:7.1f} {v / cnt[k]:8.2f}  {k}")
