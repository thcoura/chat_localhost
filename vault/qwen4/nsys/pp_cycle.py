#!/usr/bin/env python3
"""pp_cycle.py trace.sqlite (graph-level trace, GTRACE=graph): real timeline of the prefill per device from the graph
executions and the directly launched kernels: busy share (union), idle by gap size, how many lane streams are active
at once, and the kernels around the idle gaps."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); c = db.cursor(); S = dict(c.execute("SELECT id, value FROM StringIds").fetchall())
def union(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out
for dev in (0, 1):
    k = c.execute("SELECT start, end, streamId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=? ORDER BY start", (dev,)).fetchall()
    t0, t1 = k[0][0], max(x[1] for x in k); W = t1 - t0
    g = c.execute("SELECT start, end, streamId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=? AND start>=? AND end<=? ORDER BY start", (dev, t0, t1)).fetchall()
    allu = union([(s, e) for s, e, _ in g] + [(s, e) for s, e, _, _ in k]); busy = sum(e - s for s, e in allu)
    gaps = [(a[1], b[0]) for a, b in zip(allu, allu[1:])]
    hist = collections.Counter(); ht = collections.Counter()
    for a, b in gaps:
        d = (b - a)/1e3; key = "<5" if d < 5 else "5-50" if d < 50 else "50-200" if d < 200 else "200-1000" if d < 1000 else ">1000"
        hist[key] += 1; ht[key] += b - a
    print(f"== GPU{dev}: window {W/1e6:.0f} ms, graph records {len(g)}, direct kernels {len(k)}, busy (union) {busy/W*100:.1f}%, graph time sum {sum(e-s for s,e,_ in g)/W*100:.1f}%, direct kernel time {sum(e-s for s,e,_,_ in k)/W*100:.1f}%")
    print("   idle by gap size (us): " + ", ".join(f"{b}: {ht[b]/W*100:.1f}% (n={hist[b]})" for b in ("<5", "5-50", "50-200", "200-1000", ">1000")))
    by = collections.defaultdict(list)
    for s, e, st in g: by[st].append((s, e))
    lanes = sorted(by, key=lambda st: -sum(e - s for s, e in by[st]))[:4]
    U = {st: union(by[st]) for st in lanes}
    print("   graph time per stream: " + ", ".join(f"{st}: {sum(e-s for s,e in U[st])/W*100:.1f}%" for st in lanes))
    lanes = [st for st in lanes if sum(e - s for s, e in U[st])/W > 0.03]
    ev = sorted([(s, 1) for st in lanes for s, e in U[st]] + [(e, -1) for st in lanes for s, e in U[st]]); act = 0; last = t0; h = collections.Counter()
    for t, d in ev:
        h[act] += t - last; last = t; act += d
    h[act] += t1 - last
    print("   lane streams with graph work at once: " + ", ".join(f"{n}: {h[n]/W*100:.1f}%" for n in sorted(h)))
    names = collections.Counter(); nt = collections.Counter()
    for s, e, st, n in k: names[S.get(n, "?")] += 1; nt[S.get(n, "?")] += e - s
    print("   direct kernels: " + ", ".join(f"{n} {nt[n]/W*100:.1f}% (n={names[n]})" for n, _ in nt.most_common(6)))
