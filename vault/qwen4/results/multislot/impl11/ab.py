import sqlite3, sys, statistics as st
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
for d in (0, 1):
    ev = c.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=? UNION ALL SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=? UNION ALL SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=? and bytes>4096", (d,d,d)).fetchall()
    ev.sort()
    # merge into busy segments separated by gaps > 40us
    segs = []; s0, e0 = ev[0]
    for s, e in ev[1:]:
        if s - e0 > 40000:
            segs.append((s0, e0)); s0, e0 = s, e
        else:
            e0 = max(e0, e)
    segs.append((s0, e0))
    # step = big segment (>5ms); draft = segment between two big ones
    A, B, D, T, other = [], [], [], [], []
    for i in range(1, len(segs) - 1):
        L = segs[i][1] - segs[i][0]
        if 300e3 < L < 1500e3 and segs[i-1][1]-segs[i-1][0] > 5e6 and segs[i+1][1]-segs[i+1][0] > 5e6:
            A.append(segs[i][0] - segs[i-1][1]); B.append(segs[i+1][0] - segs[i][1]); D.append(L); T.append(segs[i+1][1]-segs[i+1][0])
    n = len(A)
    print('GPU%d: steps with clean pattern %d of %d segs; mean idle A (bigspan end->draft start) %.0f us (median %.0f), draft span %.0f, idle B (draft end->target start) %.0f us (median %.0f), big span %.0f' % (d, n, len(segs), st.mean(A)/1e3, st.median(A)/1e3, st.mean(D)/1e3, st.mean(B)/1e3, st.median(B)/1e3, st.mean(T)/1e3))
