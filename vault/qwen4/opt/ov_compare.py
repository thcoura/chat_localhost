#!/usr/bin/env python3
"""ov_compare.py: layer outputs of four runs on the same short prompt (-ub 512): overlap on (chunks of 256 columns per
record) single/chunked selection, overlap off (whole 512 columns) single/chunked. Prints, per layer, the relative
difference of the first ubatch of each run against the overlap-off single-pass run."""
import struct, collections, numpy as np
D = "$MODELS_DIR/qwen4/results/"
def load(p):
    d = collections.defaultdict(list); f = open(D + p, "rb")
    while True:
        h = f.read(24)
        if len(h) < 24: break
        nl, ty, n0, n1, n2, n3 = struct.unpack("6i", h); name = f.read(nl).decode()
        b = f.read(n0 * n1 * n2 * n3 * 4)
        if name.startswith("linear_attn_out"): d[name].append(np.frombuffer(b, dtype=np.float32).reshape(n1, n0))
    return d
R = load("bis_noov_single.bin"); runs = {"ov single": load("bis_single.bin"), "ov chunked": load("bis_chunk.bin"), "no-ov chunked": load("bis_noov_chunk.bin")}
def first_ubatch(d, name, ncol):
    # records of the first full ubatch: one of ncol columns, or consecutive pieces that add up to it
    recs = [r for r in d[name] if r.shape[0] > 2]
    out = []; n = 0
    for r in recs:
        out.append(r); n += r.shape[0]
        if n >= ncol: break
    return np.concatenate(out)[:ncol]
for name in sorted(R, key=lambda s: int(s.split("-")[-1])):
    ref = first_ubatch(R, name, 512); line = f"{name:20s} ref rms {np.sqrt((ref**2).mean()):.3e} |"
    for k, d in runs.items():
        x = first_ubatch(d, name, 512)
        if x.shape != ref.shape: line += f" {k}: shape {x.shape}"; continue
        e0 = np.abs(x[:256] - ref[:256]).max() / (np.abs(ref).max() + 1e-12); e1 = np.abs(x[256:] - ref[256:]).max() / (np.abs(ref).max() + 1e-12)
        line += f" {k}: rows 0-255 {e0:.1e}, rows 256-511 {e1:.1e} |"
    print(line)
