import sqlite3, sys, bisect, statistics as st
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
S = dict(c.execute("SELECT id, value FROM StringIds"))
d = 0
t0, t1 = c.execute("SELECT min(start), max(end) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (d,)).fetchone()
ev = c.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE deviceId=? AND start>=? AND end<=? UNION ALL SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (d,t0,t1,d)).fetchall()
ev.sort(); U = []
for s, e in ev:
    if U and s <= U[-1][1]: U[-1][1] = max(U[-1][1], e)
    else: U.append([s, e])
Us = [u[0] for u in U]
tid = c.execute("SELECT globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME GROUP BY globalTid ORDER BY count(*) DESC LIMIT 1").fetchone()[0]
rt = c.execute("SELECT start,end,nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid=? ORDER BY start", (tid,)).fetchall()
rs = [r[0] for r in rt]
nm = [S[r[2]].split('_v')[0] for r in rt]
# bursts of cudaStreamWaitEvent
bursts = []
i = 0
while i < len(rt):
    if nm[i] == 'cudaStreamWaitEvent':
        j = i
        while j + 1 < len(rt) and nm[j+1] == 'cudaStreamWaitEvent': j += 1
        bursts.append((rt[i][0], j - i + 1)); i = j + 1
    else: i += 1
bs = [b[0] for b in bursts]
X = [r[0] for r in c.execute("SELECT end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=? AND copyKind=2 AND bytes=131072 ORDER BY start", (d,))]
R = {k: [] for k in ['A0', 'A', 'A_host_before_W8', 'A_W8_to_launch', 'A_launch_to_gpu', 'draft_gpu', 'B', 'B_X_to_W32', 'B_W32_to_launch', 'B_launch_to_gpu', 'step']}
prevTG = None
for x in X:
    j = bisect.bisect_right(Us, x) - 1
    if j < 3 or j + 2 >= len(U): continue
    # draft busy start: walk back over gaps <= 30us
    i = j
    while i > 0 and U[i][0] - U[i-1][1] <= 30000: i -= 1
    DS = U[i][0]; CE = U[i-1][1]
    # catch-up start: walk back from i-1 over gaps <= 30 us, preceding gap is A0
    k = i - 1
    while k > 0 and U[k][0] - U[k-1][1] <= 30000: k -= 1
    A0 = U[k][0] - U[k-1][1]
    DE = max(U[j][1], x)
    m = j + 1
    while m < len(U) and U[m][0] < DE: m += 1
    TG = U[m][0]
    # W8: last waitEvent burst of size 8 before DS; W32: first burst of size>=16 after x
    q = bisect.bisect_left(bs, DS) - 1
    while q >= 0 and bursts[q][1] != 8: q -= 1
    W8 = bursts[q][0]
    q = bisect.bisect_left(bs, x)
    while q < len(bursts) and bursts[q][1] < 16: q += 1
    if q >= len(bursts): continue
    W32 = bursts[q][0]
    # first cudaGraphLaunch after W8 and after W32
    a = bisect.bisect_left(rs, W8)
    while nm[a] != 'cudaGraphLaunch': a += 1
    LD = rt[a][0]
    b = bisect.bisect_left(rs, W32)
    while nm[b] != 'cudaGraphLaunch': b += 1
    LT = rt[b][0]
    if not (CE < DS < x < TG and W8 < DS and W32 < TG): continue
    R['A0'].append(A0); R['A'].append(DS - CE); R['A_host_before_W8'].append(max(0, W8 - CE)); R['A_W8_to_launch'].append(LD - max(W8, CE)); R['A_launch_to_gpu'].append(DS - LD)
    R['draft_gpu'].append(DE - DS); R['B'].append(TG - DE); R['B_X_to_W32'].append(W32 - DE); R['B_W32_to_launch'].append(LT - W32); R['B_launch_to_gpu'].append(TG - LT)
    if prevTG: R['step'].append(TG - prevTG)
    prevTG = TG
print('steps analysed %d' % len(R['A']))
for k, v in R.items():
    if v: print('%-20s mean %6.0f us  median %6.0f us' % (k, st.mean(v)/1e3, st.median(v)/1e3))

# host composition between target GPU end (TE) and W8 (draft llama_process start), and between X and W32, and W32..LT
import collections
def comp(a, b):
    i = max(0, bisect.bisect_left(rs, a) - 5); out = collections.Counter(); cov = 0
    while i < len(rt) and rt[i][0] < b:
        ov = min(rt[i][1], b) - max(rt[i][0], a)
        if ov > 0: out[nm[i]] += ov; cov += ov
        i += 1
    out['NOCALL'] = (b - a) - cov
    return out
tot = {k: collections.Counter() for k in ['TE->W8', 'W8->LD', 'X->W32', 'W32->LT']}
n = 0
for x in X:
    j = bisect.bisect_right(Us, x) - 1
    if j < 3 or j + 2 >= len(U): continue
    i = j
    while i > 0 and U[i][0] - U[i-1][1] <= 30000: i -= 1
    DS = U[i][0]; CE = U[i-1][1]
    k = i - 1
    while k > 0 and U[k][0] - U[k-1][1] <= 30000: k -= 1
    TE = U[k-1][1]
    q = bisect.bisect_left(bs, DS) - 1
    while q >= 0 and bursts[q][1] != 8: q -= 1
    W8 = bursts[q][0]
    q = bisect.bisect_left(bs, x)
    while q < len(bursts) and bursts[q][1] < 16: q += 1
    if q >= len(bursts): continue
    W32 = bursts[q][0]
    a = bisect.bisect_left(rs, W8)
    while nm[a] != 'cudaGraphLaunch': a += 1
    LD = rt[a][0]
    b2 = bisect.bisect_left(rs, W32)
    while nm[b2] != 'cudaGraphLaunch': b2 += 1
    LT = rt[b2][0]
    if not (TE < W8 < LD and x < W32 < LT): continue
    n += 1
    for key, (a1, b1) in {'TE->W8': (TE, W8), 'W8->LD': (W8, LD), 'X->W32': (x, W32), 'W32->LT': (W32, LT)}.items():
        tot[key] += comp(a1, b1)
for key, cc in tot.items():
    s = sum(cc.values())
    print('%-8s total %5.0f us/step: %s' % (key, s/n/1e3, ', '.join('%s %.0f' % (k2, v/n/1e3) for k2, v in cc.most_common(7))))
