#!/usr/bin/env python3
"""fusion_cmp.py fd_A.bin fd_B.bin fd_C.bin: per record of each name, A vs B (bitwise), and the error of A and of B
against C (reference arithmetic without fusions): max abs difference relative to the tensor's rms."""
import struct, sys
import numpy as np
def load(p):
    out = {}; order = []
    f = open(p, "rb")
    while True:
        h = f.read(24)
        if len(h) < 24: break
        nl, ty, n0, n1, n2, n3 = struct.unpack("6i", h); name = f.read(nl).decode()
        assert ty == 0, ty
        d = np.frombuffer(f.read(n0*n1*n2*n3*4), dtype=np.float32)
        if name not in out: order.append(name)
        out.setdefault(name, []).append(d)
    return out, order
A, order = load(sys.argv[1]); B, _ = load(sys.argv[2]); C, _ = load(sys.argv[3])
key = lambda n: int(n.split("-")[-1])
worst = []
for n in sorted(order, key=key):
    a = A[n]; b = B.get(n, []); c = C.get(n, [])
    row = []
    for i in range(min(len(a), len(b), len(c))):
        if a[i].size != b[i].size or a[i].size != c[i].size: row.append("shape"); continue
        rms = float(np.sqrt(np.mean(c[i].astype(np.float64)**2))) + 1e-30
        ea = float(np.max(np.abs(a[i] - c[i])))/rms; eb = float(np.max(np.abs(b[i] - c[i])))/rms
        same = np.array_equal(a[i], b[i])
        row.append(("=" if same else "x") + f"{ea:.1e}/{eb:.1e}")
        worst.append((ea, eb, n, i))
    print(f"{n:12s} " + " ".join(row))
print("largest error of A vs C:", sorted(worst, reverse=True)[:5])
print("largest error of B vs C:", sorted(worst, key=lambda x: -x[1])[:5])
