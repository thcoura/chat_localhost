#!/usr/bin/env python3
"""gen_cycle.py trace.sqlite (graph-level trace, GTRACE=graph): timeline of the generation per device from the graph
executions (CUPTI_ACTIVITY_KIND_GRAPH_TRACE) and the directly launched kernels (the all-reduce kernels): busy share,
and for every all-reduce cycle the gap between the end of the all-reduce kernel and the next graph work, the graph
time, the gap before the all-reduce kernel and the kernel itself."""
import sqlite3, sys, statistics as st, collections
db = sqlite3.connect(sys.argv[1]); c = db.cursor(); S = dict(c.execute("SELECT id, value FROM StringIds").fetchall())
for dev in (0, 1):
    k = c.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=? ORDER BY start", (dev,)).fetchall()
    # the graph records cover the whole session, the kernel records only the collection window
    g = c.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=? AND start>=? AND end<=? ORDER BY start", (dev, k[0][0], k[-1][1])).fetchall()
    ar = [(s, e) for s, e, n in k if S.get(n, "") == "ggml_cuda_ar_kernel"]
    ev = sorted([(s, e, 0) for s, e in g] + [(s, e, 1) for s, e, n in k])
    t0, t1 = ev[0][0], max(e for s, e, _ in ev); W = (t1 - t0)/1e3
    busy = 0; last = None; gaps = collections.Counter(); gapt = collections.Counter()
    for s, e, kind in ev:
        if last is not None and s > last:
            d = (s - last)/1e3; b = "<5" if d < 5 else "5-20" if d < 20 else "20-50" if d < 50 else "50-200" if d < 200 else ">200"
            gaps[b] += 1; gapt[b] += d
        busy += (e - s) if last is None or s >= last else max(0, e - last); last = e if last is None else max(last, e)
    gb = sum(e - s for s, e in g)/1e3; ab = sum(e - s for s, e in ar)/1e3
    print(f"== GPU{dev}: window {W/1e3:.0f} ms, graph records {len(g)}, all-reduce kernels {len(ar)}, busy (union) {busy/1e3/W*100:.1f}%, graph time sum {gb/W*100:.1f}%, all-reduce kernel {ab/W*100:.1f}% (avg {ab/len(ar):.1f} us)")
    print("   idle by gap size (us): " + ", ".join(f"{b}: {gapt[b]/W*100:.1f}% (n={gaps[b]})" for b in ("<5", "5-20", "20-50", "50-200", ">200")))
    # per all-reduce cycle
    a2g = []; g2a = []; gd = []; gi = 0; gs = sorted(g)
    import bisect
    starts = [s for s, e in gs]
    for i, (s, e) in enumerate(ar[:-1]):
        j = bisect.bisect_left(starts, e); nxt = ar[i+1][0]
        if j < len(gs) and gs[j][0] < nxt:
            a2g.append((gs[j][0] - e)/1e3)
            j2 = bisect.bisect_left(starts, nxt) - 1
            lastg = max(x[1] for x in gs[j:j2+1]); g2a.append((nxt - lastg)/1e3); gd.append((lastg - gs[j][0])/1e3)
    q = lambda v: f"median {st.median(v):6.1f} mean {st.mean(v):6.1f} p90 {sorted(v)[int(len(v)*0.9)]:6.1f}"
    print(f"   cycles with graph work: {len(a2g)} of {len(ar)-1}")
    print(f"   all-reduce end -> first graph start (us): {q(a2g)}   sum {sum(a2g)/W*100:.1f}% of window")
    print(f"   graph work span (us):                     {q(gd)}   sum {sum(gd)/W*100:.1f}%")
    print(f"   last graph end -> all-reduce start (us):  {q(g2a)}   sum {sum(g2a)/W*100:.1f}%")
