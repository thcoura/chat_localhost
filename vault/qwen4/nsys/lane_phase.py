#!/usr/bin/env python3
"""lane_phase.py trace.sqlite [dev=0]: are the lanes of the split overlap in phase? Per stream of a device: busy share;
share of the window with 0, 1, 2, 3 streams active; and for the idle gaps > 100 us of the device, per lane stream the
last kernel before the gap and the first after it (what each lane was waiting for)."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); c = db.cursor(); dev = int(sys.argv[2]) if len(sys.argv) > 2 else 0
S = dict(c.execute("SELECT id, value FROM StringIds").fetchall())
rows = c.execute("SELECT start, end, streamId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=? ORDER BY start", (dev,)).fetchall()
t0 = rows[0][0]; t1 = max(r[1] for r in rows); W = t1 - t0
by = collections.defaultdict(list)
for s, e, st, n in rows: by[st].append((s, e, n))
big = sorted(by, key=lambda st: -sum(e - s for s, e, n in by[st]))[:4]
def union(iv):
    out = []; 
    for s, e in sorted(iv):
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out
U = {st: union([(s, e) for s, e, n in by[st]]) for st in big}
for st in big:
    print(f"stream {st}: kernels {len(by[st])}, busy {sum(e-s for s,e in U[st])/W*100:.1f}% of window")
lanes = [st for st in big if sum(e-s for s,e in U[st])/W > 0.05]
ev = []
for st in lanes:
    for s, e in U[st]: ev.append((s, 1)); ev.append((e, -1))
ev.sort(); act = 0; last = t0; hist = collections.Counter()
for t, d in ev:
    hist[act] += t - last; last = t; act += d
hist[act] += t1 - last
print("streams active at once: " + ", ".join(f"{k}: {hist[k]/W*100:.1f}%" for k in sorted(hist)))
allu = union([(s, e) for s, e, st, n in rows]); gaps = [(a[1], b[0]) for a, b in zip(allu, allu[1:]) if b[0] - a[1] > 100_000]
print(f"device idle gaps > 100 us: {len(gaps)}, {sum(b-a for a,b in gaps)/W*100:.1f}% of window")
import bisect
starts = {st: [s for s, e, n in by[st]] for st in lanes}
pat = collections.Counter(); wait = collections.defaultdict(list)
for a, b in gaps:
    key = []
    for st in lanes:
        i = bisect.bisect_right(starts[st], a) - 1
        prev = by[st][i] if i >= 0 else None; nxt = by[st][i+1] if i + 1 < len(by[st]) else None
        if prev is None or nxt is None: key.append("-"); continue
        key.append(f"{S[prev[2]][:22]}>{S[nxt[2]][:22]}")
        wait[st].append(((a - prev[1])/1e3, (nxt[0] - b)/1e3))
    pat[" | ".join(sorted(key))] += 1
for k, v in pat.most_common(8): print(f"  n={v:4d}  {k}")
for st in lanes:
    w = wait[st]
    if w: print(f"  stream {st}: idle before the gap median {sorted(x[0] for x in w)[len(w)//2]:.0f} us, resumes after the gap end median {sorted(x[1] for x in w)[len(w)//2]:.0f} us")
