#!/usr/bin/env python3
"""fusion_check.py dump_dev0.bin dump_dev1.bin: per layer and record, the worst relative residual over the tokens of
ffn_out against the span of the 8 expert outputs and the gated shared expert (least squares), with the tensors of the
two devices added. ffn_out is computed after the all-reduce (BF16 wire), so a correct weighted sum leaves a residual
of a few 1e-3; a result written over its own inputs leaves a large one."""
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
THR = 2e-2
layers = sorted({int(n.split("-")[-1]) for n in R0 if n.startswith("ffn_out-")})
bad = 0; total = 0; worst = (0.0, None); mirror = 0.0
for il in layers:
    row = []
    n = min(len(R0.get(f"ffn_out-{il}", [])), len(R1.get(f"ffn_out-{il}", [])), len(R0.get(f"ffn_moe_down-{il}", [])), len(R1.get(f"ffn_moe_down-{il}", [])))
    for r in range(n):
        o0, so = R0[f"ffn_out-{il}"][r]; o1, _ = R1[f"ffn_out-{il}"][r]
        d0, sd = R0[f"ffn_moe_down-{il}"][r]; d1, sd1 = R1[f"ffn_moe_down-{il}"][r]
        s0, _ = R0[f"ffn_shexp_gated-{il}"][r]; s1, _ = R1[f"ffn_shexp_gated-{il}"][r]
        ne, k, nt = sd[:3]
        if sd != sd1 or so[0] != ne or so[1] != nt: row.append("shape"); continue
        mirror = max(mirror, float(np.max(np.abs(o0 - o1))))
        y = o0.astype(np.float64).reshape(nt, ne)
        # basis: the 8 expert outputs and the gated shared expert (its coefficient is free: the shared expert is not
        # a partial sum like the experts, the dumps of the two devices hold it whole)
        X = np.concatenate([(d0.astype(np.float64) + d1).reshape(nt, k, ne),
                            (s0.astype(np.float64) + s1).reshape(nt, 1, ne)], axis=1)   # [t, s, e]
        G = np.einsum("tse,tue->tsu", X, X) + 1e-12*np.eye(k + 1)
        b = np.einsum("tse,te->ts", X, y)
        w = np.linalg.solve(G, b[..., None])[..., 0]
        res = np.linalg.norm(np.einsum("ts,tse->te", w, X) - y, axis=1)/(np.linalg.norm(y, axis=1) + 1e-30)
        nbad = int(np.sum(res > THR)); total += nt; bad += nbad
        if res.max() > worst[0]: worst = (float(res.max()), (il, r, int(res.argmax())))
        row.append(f"{res.max():.1e}" + (f"!{nbad}" if nbad else ""))
    print(f"layer {il:2d}: " + " ".join(row))
print(f"tokens checked {total}, tokens with residual > {THR:g}: {bad}, worst residual {worst[0]:.2e} at (layer, record, token) {worst[1]}, ffn_out max difference between the devices {mirror:.3g}")
