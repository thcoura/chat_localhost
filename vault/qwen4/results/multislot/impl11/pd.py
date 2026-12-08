exec(open('phases.py').read().split("print('steps analysed")[0])
import collections
c2 = db.cursor()
# host calls of D2H 32768 on stream 22 (pending_h fetch) via memcpy correlation
corr = set(r[0] for r in c2.execute("SELECT correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=0 AND copyKind=2 AND bytes=32768"))
rtc = c2.execute("SELECT start,end,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid=? ORDER BY start", (tid,)).fetchall()
pend_end = [r[1] for r in rtc if r[2] in corr]
def nocall(a, b):
    i = max(0, bisect.bisect_left(rs, a) - 5); cov = 0; calls = 0
    while i < len(rt) and rt[i][0] < b:
        ov = min(rt[i][1], b) - max(rt[i][0], a)
        if ov > 0: cov += ov; calls += 1
        i += 1
    return (b - a) - cov, cov
acc = collections.defaultdict(list)
for x in X:
    j = bisect.bisect_right(Us, x) - 1
    if j < 3: continue
    i = j
    while i > 0 and U[i][0] - U[i-1][1] <= 30000: i -= 1
    DS = U[i][0]; CE = U[i-1][1]
    q = bisect.bisect_left(bs, DS) - 1
    while q >= 0 and bursts[q][1] != 8: q -= 1
    W8 = bursts[q][0]
    p = bisect.bisect_left(pend_end, W8) - 1
    if p < 0: continue
    PD = pend_end[p]
    if not (PD < W8 and W8 - PD < 2e6): continue
    nc, cv = nocall(PD, W8); acc['PD->W8 total'].append(W8 - PD); acc['PD->W8 nocall'].append(nc); acc['PD->W8 cuda'].append(cv)
    a = max(PD, CE)
    nc2, cv2 = nocall(a, W8); acc['max(PD,CE)->W8 total'].append(W8 - a); acc['  nocall'].append(nc2); acc['  cuda'].append(cv2)
    acc['PD - CE (neg = PD before catch-up end)'].append(PD - CE)
for k, v in acc.items(): print('%-42s mean %6.0f  median %6.0f us  (n=%d)' % (k, st.mean(v)/1e3, st.median(v)/1e3, len(v)))
