import sqlite3, sys, statistics as st, bisect
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
for d in (0, 1):
    t0, t1 = c.execute("SELECT min(start), max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (d,)).fetchone()
    ev = c.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=? AND start>=? AND end<=? UNION ALL SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (d,t0,t1,d)).fetchall()
    ev.sort()
    # union busy intervals
    U = []
    for s, e in ev:
        if U and s <= U[-1][1]: U[-1][1] = max(U[-1][1], e)
        else: U.append([s, e])
    X = [r[0] for r in c.execute("SELECT end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=? AND copyKind=2 AND bytes=131072 ORDER BY start", (d,))]
    starts = [u[0] for u in U]
    A, B, Dd, steps = [], [], [], []
    for x in X:
        j = bisect.bisect_right(starts, x) - 1   # interval containing/preceding x
        if j < 1 or j + 1 >= len(U): continue
        # B: idle from end of draft (U[j] end, or x) to next busy start
        dend = max(U[j][1], x) if U[j][1] >= x - 50000 else x
        k = j + 1
        while k < len(U) and U[k][0] < dend: k += 1
        b = U[k][0] - dend
        # A: walk back from j until a gap > 30us
        i = j
        while i > 0 and U[i][0] - U[i-1][1] <= 30000: i -= 1
        a = U[i][0] - U[i-1][1]
        # idle inside the draft span (small gaps)
        inner = sum(U[m][0] - U[m-1][1] for m in range(i+1, j+1))
        A.append(a); B.append(b); Dd.append(dend - U[i][0])
    win = (t1 - t0) / 1e6
    print('GPU%d: %d anchors in %.0f ms. idle A (before draft) mean %.0f med %.0f us | draft span mean %.0f us | idle B (draft end -> target) mean %.0f med %.0f us' % (d, len(A), win, st.mean(A)/1e3, st.median(A)/1e3, st.mean(Dd)/1e3, st.mean(B)/1e3, st.median(B)/1e3))
