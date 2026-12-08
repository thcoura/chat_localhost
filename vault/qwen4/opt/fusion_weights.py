#!/usr/bin/env python3
"""fusion_weights.py dump_dev0.bin dump_dev1.bin: the router weights that the fused MoE reduction applied, recovered by
least squares from ffn_out, the expert outputs and the gated shared expert (tensors of the two devices added). The
router weights of this model are normalized: per token they are positive and add up to 1, and the shared expert enters
with a fixed coefficient. Prints, per layer and record, the worst |sum(w) - 1|, the smallest weight and the spread of
the shared expert coefficient: weights read from memory that something else overwrote do not keep these properties."""
import struct, sys
import numpy as np
def load(p):
    recs = {}
    f = open(p, "rb")
    while True:
        h = f.read(24)
        if len(h) < 24: break
        nl, ty, n0, n1, n2, n3 = struct.unpack("6i", h); name = f.read(nl).decode()
        d = np.frombuffer(f.read(n0*n1*n2*n3*4), dtype=np.float32)
        recs.setdefault(name, []).append((d, (n0, n1, n2, n3)))
    return recs
R0 = load(sys.argv[1]); R1 = load(sys.argv[2])
layers = sorted({int(n.split("-")[-1]) for n in R0 if n.startswith("ffn_out-")})
tot = 0; bad = 0; worst = (0.0, None)
for il in layers:
    row = []
    n = min(len(R0.get(f"ffn_out-{il}", [])), len(R1.get(f"ffn_moe_down-{il}", [])))
    for r in range(n):
        o0, so = R0[f"ffn_out-{il}"][r]
        d0, sd = R0[f"ffn_moe_down-{il}"][r]; d1, _ = R1[f"ffn_moe_down-{il}"][r]
        s0, _ = R0[f"ffn_shexp_gated-{il}"][r]; s1, _ = R1[f"ffn_shexp_gated-{il}"][r]
        ne, k, nt = sd[:3]
        if so[1] != nt: row.append("shape"); continue
        y = o0.astype(np.float64).reshape(nt, ne)
        X = np.concatenate([(d0.astype(np.float64) + d1).reshape(nt, k, ne), (s0.astype(np.float64) + s1).reshape(nt, 1, ne)], axis=1)
        G = np.einsum("tse,tue->tsu", X, X) + 1e-12*np.eye(k + 1)
        w = np.linalg.solve(G, np.einsum("tse,te->ts", X, y)[..., None])[..., 0]
        dsum = np.abs(w[:, :k].sum(axis=1) - 1.0); wmin = w[:, :k].min(axis=1); c = w[:, k]
        nb = int(np.sum((dsum > 0.02) | (wmin < -0.01) | (np.abs(c - 0.5) > 0.02)))
        tot += nt; bad += nb
        if dsum.max() > worst[0]: worst = (float(dsum.max()), (il, r, int(dsum.argmax())))
        row.append(f"{dsum.max():.0e}/{wmin.min():+.2f}/{np.abs(c - 0.5).max():.0e}" + (f"!{nb}" if nb else ""))
    print(f"layer {il:2d}: " + " ".join(row))
print(f"tokens {tot}, tokens with weights off (sum, sign or shared coefficient): {bad}, worst |sum(w) - 1| {worst[0]:.3f} at (layer, record, token) {worst[1]}")
