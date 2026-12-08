#!/usr/bin/env python3
"""topk_rows_study.py <rows.bin>: offline study of exact top-k strategies on real indexer score rows
(GGML_CUDA_TOPK_ROWS). For each dumped row: distribution facts (zeros, ties at the k-th value) and what a sampled pivot
would give: candidates = elements strictly above the pivot taken from a strided sample; the row is 'ok' when
k <= candidates <= cap (exact top-k then runs on the candidates only), else the full radix path would be the fallback."""
import sys, struct, numpy as np
f = open(sys.argv[1], "rb"); recs = []
while True:
    h = f.read(16)
    if len(h) < 16: break
    ncols, k, nrows, nl = struct.unpack("4i", h); name = f.read(nl).decode()
    a = np.frombuffer(f.read(8 * ncols), dtype=np.float32)
    if a.size < 2 * ncols: break
    recs.append((name, ncols, k, nrows, a[:ncols], a[ncols:]))
print("records", len(recs), "ncols range", min(r[1] for r in recs), max(r[1] for r in recs), "k", sorted(set(r[2] for r in recs)))
def facts(x, k):
    kth = np.partition(x, x.size - k)[x.size - k]
    return kth, int((x > kth).sum()), int((x == kth).sum()), int((x == 0).sum()), int((x < 0).sum())
print("-- distribution (row 0 of each record; large rows only)")
big = [r for r in recs if r[1] >= 8 * r[2]]
for r in big[:: max(1, len(big) // 12)]:
    kth, g, e, z, n = facts(r[4], r[2])
    print(f"  {r[0]:18s} ncols {r[1]:7d} k {r[2]}: kth {kth:10.4f}  greater {g:4d}  equal {e:6d}  zeros {z:7d} ({100*z/r[1]:.0f}%)  negative {n:7d}  max {r[4].max():.3f}")
print("-- sampled pivot: stride S, pivot = M-th largest of the sample; candidates = count(x > pivot)")
for S, M in ((64, None), (32, None), (16, None)):
    for mult in (2, 3, 4, 6):
        ok = low = 0; cands = []
        for r in big:
            for x in (r[4], r[5]):
                k = r[2]; s = x[::S]; m = min(s.size, int(np.ceil(mult * k / S)) + 1)
                piv = np.partition(s, s.size - m)[s.size - m]
                c = int((x > piv).sum()); cands.append(c)
                if c >= k: ok += 1
                else: low += 1
        cands = np.array(cands)
        print(f"  S={S:3d} rank {mult}k/S: rows {cands.size}  below k (fallback) {low} ({100*low/cands.size:.1f}%)  candidates median {int(np.median(cands))} p99 {int(np.percentile(cands, 99))} max {cands.max()}  (k={big[0][2]})")
