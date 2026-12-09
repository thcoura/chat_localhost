#!/usr/bin/env python3
"""fam.py TRACE.sqlite: per-family kernel time per generation step (node-level nsys trace of round-2 generation).
Launches = kernels grouped by correlationId. A step runs: target graphs -> head sampling graph (T) -> MTP graphs ->
draft sampling graph (D). Sampling graphs: <= 6 kernels with top_k_sample_finish; T has the larger row count.
CUPTI drops some kernel records under node tracing, so a graph launch is costed by the median of its complete launches
(launches with the max kernel count of that graph), per family. Plain launches (all-reduce, input pack) are summed."""
import sqlite3, sys, collections, statistics
db = sqlite3.connect('file:%s?mode=ro' % sys.argv[1], uri=True); c = db.cursor()
S = dict(c.execute("SELECT id, value FROM StringIds"))

def fam(name, gx, in_samp):
    n = name
    if in_samp: return 'head sampling (top-64)'
    if n.startswith('lightning_indexer'): return 'indexer score'
    if n.startswith('top_k_sample') or n.startswith('top_k_rows_sorted') or n.startswith('fwht'): return 'indexer top-k + fwht'
    if n.startswith('flash_attn'): return 'sparse attention (flash_attn)'
    if n.startswith('mul_mat_vec_q_moe') or n.startswith('topk_moe') or n.startswith('moe_weighted'): return 'MoE matvec + routing'
    if n.startswith('mul_mat_q_few') or n.startswith('quantize_mmq_few'): return 'mmq_few (+its quantize)'
    if n.startswith('mul_mat_vec_q') or n.startswith('quantize_q8_1'): return 'mmvq dense (+quantize)'
    if n.startswith('mul_mat_f') or n.startswith('mul_mat_q') or n.startswith('quantize_mmq'): return 'other matmul'
    if n.startswith('gated_delta') or n.startswith('ssm_conv'): return 'GDN core (gdn, conv)'
    if n.startswith('ggml_cuda_ar_kernel'): return 'all-reduce kernel'
    return 'other (norm, elementwise, copies)'

out = {}
for dev in (0, 1):
    rows = c.execute("SELECT start, end, shortName, gridX, gridY, graphId, correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL "
                     "WHERE deviceId=? ORDER BY start", (dev,)).fetchall()
    L = []  # launches: [cid, gid, kernels]
    idx = {}
    for r in rows:
        key = (r[6], r[5])
        if key in idx: L[idx[key]][2].append(r)
        else: idx[key] = len(L); L.append([r[6], r[5], [r]])
    L.sort(key=lambda l: l[2][0][0])
    # sampling graphs
    gk = collections.defaultdict(int); gfin = collections.defaultdict(int)
    for cid, gid, ks in L:
        if gid is None: continue
        gk[gid] = max(gk[gid], len(ks))
        for k in ks:
            if S[k[2]].startswith('top_k_sample_finish'): gfin[gid] = max(gfin[gid], k[3])
    samp = {g for g in gk if gk[g] <= 6 and gfin.get(g)}
    rowsmax = max(gfin[g] for g in samp)
    sampT = {g for g in samp if gfin[g] == rowsmax}; sampD = samp - sampT
    # complete steps: between consecutive D sampling launches
    dpos = [i for i, l in enumerate(L) if l[1] in sampD]
    i0, i1 = dpos[0] + 1, dpos[-1] + 1
    nsteps = len(dpos) - 1
    # graph templates: per graphId, per family median time over complete launches
    per = collections.defaultdict(list)
    for cid, gid, ks in L[i0:i1]:
        if gid is None or len(ks) != gk[gid]: continue
        f = collections.Counter()
        for k in ks: f[fam(S[k[2]], k[3], gid in samp)] += k[1] - k[0]
        per[gid].append(f)
    tmpl = {}
    for gid, lst in per.items():
        fams = set().union(*lst)
        tmpl[gid] = {f: statistics.median([x.get(f, 0) for x in lst]) for f in fams}
    busy = collections.Counter(); nl = collections.Counter()
    tot = collections.Counter(); region = 'T'; nlaunch = collections.Counter(); drop = [0, 0]; nogood = 0
    last_target_graph = None; head = collections.Counter()
    for cid, gid, ks in L[i0:i1]:
        if gid in sampT: region = 'M'
        reg = region
        iv = sorted((k[0], k[1]) for k in ks); u = 0; le = None
        for s0, e0 in iv:
            if le is None or s0 >= le: u += e0 - s0; le = e0
            elif e0 > le: u += e0 - le; le = e0
        busy[reg] += u; nl[reg] += 1
        if gid is not None:
            drop[0] += 1; drop[1] += len(ks) != gk[gid]
            if gid not in tmpl: nogood += 1; continue
            for f, v in tmpl[gid].items():
                tot[(reg, f)] += v
            if reg == 'T' and gid not in samp: last_target_graph = (gid, tmpl[gid])
            if gid in sampT and last_target_graph: head[last_target_graph[0]] += 1
        else:
            for k in ks: tot[(reg, fam(S[k[2]], k[3], False))] += k[1] - k[0]
        if gid in sampD: region = 'T'
    # head graph = the target graph launched right before the T sampling (its matmuls are the output head)
    hg = head.most_common(1)[0][0] if head else None
    if hg is not None:
        for f, v in tmpl[hg].items():
            tot[('T', f)] -= v * head[hg]; tot[('T', 'head (output proj graph)')] += v * head[hg]
    span = (L[i1 - 1][2][-1][1] - L[i0][2][0][0]) / nsteps
    out[dev] = {k: v / nsteps / 1e3 for k, v in tot.items()}
    print('GPU%d region busy (union of launch kernels, raw records) per step: T %.0f us (%.1f launches), M %.0f us (%.1f launches)' % (dev, busy['T'] / nsteps / 1e3, nl['T'] / nsteps, busy['M'] / nsteps / 1e3, nl['M'] / nsteps))
    print('GPU%d: %d complete steps, step span under trace %.0f us, graph launches %d with dropped records %d (%.1f%%), no template %d, head graph %s'
          % (dev, nsteps, span / 1e3, drop[0], drop[1], 100 * drop[1] / max(1, drop[0]), nogood, hg))
fams = sorted({k for d in out.values() for k in d}, key=lambda k: (k[0] != 'T', -out[0].get(k, 0)))
print('%-4s %-34s %9s %9s' % ('reg', 'family', 'GPU0 us', 'GPU1 us'))
for k in fams:
    print('%-4s %-34s %9.1f %9.1f' % (k[0], k[1], out[0].get(k, 0), out[1].get(k, 0)))
for r in 'TM':
    print('%-4s %-34s %9.1f %9.1f' % (r, 'SUM', sum(v for k, v in out[0].items() if k[0] == r), sum(v for k, v in out[1].items() if k[0] == r)))
print('%-4s %-34s %9.1f %9.1f' % ('all', 'SUM', sum(out[0].values()), sum(out[1].values())))
