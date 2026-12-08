#!/usr/bin/env python3
"""dump_bisect.py <a.bin> <b.bin>: first tensors that differ between two GGML_CUDA_DUMP_FILE dumps, in dump order of a.
Per name and record: equal bytes or not, and for f32 the largest absolute and relative difference."""
import sys, struct, collections, numpy as np
def load(p):
    out = []; idx = collections.Counter(); f = open(p, "rb")
    while True:
        h = f.read(24)
        if len(h) < 24: break
        nl, ty, n0, n1, n2, n3 = struct.unpack("6i", h); name = f.read(nl).decode()
        esz = {0: 4, 1: 2, 26: 4, 24: 1, 25: 2, 27: 8}.get(ty, 4)
        b = f.read(n0 * n1 * n2 * n3 * esz)
        out.append((name, idx[name], ty, (n0, n1, n2, n3), b)); idx[name] += 1
    return out
A = load(sys.argv[1]); B = {(n, i): (ty, sh, b) for n, i, ty, sh, b in load(sys.argv[2])}
print("records", len(A), len(B)); shown = 0; ndiff = 0; nmiss = 0
for n, i, ty, sh, b in A:
    o = B.get((n, i))
    if o is None or o[1] != sh:
        nmiss += 1; continue
    if o[2] == b: continue
    ndiff += 1
    if shown < 14:
        shown += 1
        if ty == 0:
            x = np.frombuffer(b, dtype=np.float32); y = np.frombuffer(o[2], dtype=np.float32); d = np.abs(x - y)
            print(f"  DIFF {n} rec {i} shape {sh}: {int((d > 0).sum())}/{x.size} values differ, max abs {d.max():.3e}, max rel {float((d / (np.abs(x) + 1e-12)).max()):.3e}, rms {float(np.sqrt((x**2).mean())):.3e}")
        else:
            print(f"  DIFF {n} rec {i} shape {sh} type {ty}")
print("tensors that differ:", ndiff, "of", len(A), "| missing or other shape in b:", nmiss)
