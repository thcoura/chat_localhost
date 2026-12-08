#!/usr/bin/env python3
"""topk_compare.py <ref.txt> <other.txt> [n_records]: overlap of the indexer picks of two runs.
Each line (GGML_CUDA_TOPK_DUMP): '<tensor name> <k> <n_candidates>: <sorted picks>'. Records are compared in order
while the two runs still execute the same sequence of top-k calls (same name and k); the overlap of record i is
|A & B| / k. Printed: per-layer mean overlap over the first decode steps, and how it evolves."""
import sys, collections
def load(p):
    out = []
    for l in open(p):
        h, _, v = l.partition(":")
        name, k, n = h.rsplit(" ", 2)
        out.append((name, int(k), int(n), set(map(int, v.split()))))
    return out
a, b = load(sys.argv[1]), load(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else min(len(a), len(b))
per = collections.defaultdict(list); seq = []
for i in range(min(N, len(a), len(b))):
    (na, ka, ca, sa), (nb, kb, cb, sb) = a[i], b[i]
    if na != nb or ka != kb:
        print(f"sequence diverges at record {i}: {na} k={ka} vs {nb} k={kb}"); break
    ov = len(sa & sb) / ka
    per[na].append(ov); seq.append(ov)
print(f"records compared: {len(seq)}  (k={a[0][1]} of {a[0][2]} candidates in the first record)")
for name in sorted(per, key=lambda s: (len(s), s)):
    v = per[name]
    print(f"  {name:28s} n={len(v):5d} mean overlap {100*sum(v)/len(v):6.2f}%  min {100*min(v):6.2f}%  identical {sum(1 for x in v if x == 1.0)}/{len(v)}")
for lo in range(0, len(seq), max(1, len(seq)//8)):
    w = seq[lo:lo + max(1, len(seq)//8)]
    print(f"  records {lo:6d}+: mean overlap {100*sum(w)/len(w):6.2f}%")
