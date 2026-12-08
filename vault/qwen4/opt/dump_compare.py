#!/usr/bin/env python3
"""dump_compare.py <single.bin> <chunked.bin>: compare the indexer picks and row lists of two runs
(GGML_CUDA_DUMP_NAME=indexer_top_k,indexer_sel_rows). The single pass has one top_k [k, n_tok] per layer and ubatch;
the chunked run has indexer_top_k-L (first chunk) and indexer_top_k_c1-L (second chunk). Picks are compared per row as
sets, row lists per group as sets (entries -1 are padding)."""
import sys, struct, collections, numpy as np
def load(p):
    d = collections.defaultdict(list); f = open(p, "rb")
    while True:
        h = f.read(24)
        if len(h) < 24: break
        nl, ty, n0, n1, n2, n3 = struct.unpack("6i", h); name = f.read(nl).decode()
        nb = n0 * n1 * n2 * n3 * 4
        b = f.read(nb)
        if len(b) < nb: break
        d[name].append(np.frombuffer(b, dtype=np.int32).reshape(n3 * n2 * n1, n0))
    return d
A, B = load(sys.argv[1]), load(sys.argv[2])
print("names single:", len(A), "chunked:", len(B))
tot = bad = 0; first = []
for name in sorted(A):
    if "top_k" not in name or "_c" in name: continue
    L = name.split("-")[-1]; c1 = B.get(f"indexer_top_k_c1-{L}", [])
    for i, a in enumerate(A[name]):
        if i >= len(B.get(name, [])): break
        b0 = B[name][i]; nt = a.shape[0]
        if b0.shape[0] == nt: b = b0
        elif i < len(c1) and b0.shape[0] + c1[i].shape[0] == nt: b = np.concatenate([b0, c1[i]])
        else: continue
        for r in range(nt):
            tot += 1
            if set(a[r].tolist()) != set(b[r].tolist()):
                bad += 1
                if len(first) < 8: first.append((name, i, r, len(set(a[r].tolist()) ^ set(b[r].tolist()))))
print(f"top_k rows compared {tot}, different sets {bad}", first)
tot = bad = 0; first = []
for name in sorted(A):
    if "sel_rows" not in name: continue
    for i, a in enumerate(A[name]):
        if i >= len(B.get(name, [])): break
        b = B[name][i]
        if a.shape != b.shape:
            print("shape differs", name, i, a.shape, b.shape); continue
        for g in range(a.shape[0]):
            tot += 1
            sa, sb = sorted(x for x in a[g].tolist() if x >= 0), sorted(x for x in b[g].tolist() if x >= 0)
            if sa != sb or not np.array_equal(a[g], b[g]):
                bad += 1
                if len(first) < 8: first.append((name, i, g, "set" if sa != sb else "order", len(set(sa) ^ set(sb))))
print(f"sel_rows groups compared {tot}, different {bad}", first)
