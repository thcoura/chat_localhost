#!/usr/bin/env python3
"""turn_split.py <sqlite>: kernel time by category for the last request only (kernels after the last idle gap > 1 s on GPU0),
split into the prefill part (until the first decode-sized gap pattern is not used: simply all kernels) per GPU."""
import sqlite3, sys, collections
sys.path.insert(0, "$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/nsys")
db = sqlite3.connect(sys.argv[1]); S = dict(db.execute("select id, value from StringIds"))
K = sorted((s, e, d, S.get(n, "")) for d, s, e, n in db.execute("select deviceId,start,end,demangledName from CUPTI_ACTIVITY_KIND_KERNEL"))
K0 = [k for k in K if k[2] == 0]; t_last = K0[0][0]; ce = K0[0][1]
for s, e, d, n in K0[1:]:
    if s - ce > 1e9: t_last = s
    ce = max(ce, e)
T = [k for k in K if k[0] >= t_last]; t1 = max(e for _, e, _, _ in T); W = (t1 - t_last) / 1e9
def cat(n):
    for key, c in (("flash_attn_ext_f16", "FA"), ("flash_attn_ext_vec", "FA vec"), ("flash_attn", "FA aux"), ("mul_mat_q", "MMQ"), ("quantize_mmq", "MMQ"),
                   ("gated_delta", "GDN"), ("ssm_conv", "GDN"), ("ggml_cuda_ar", "all-reduce"), ("mul_mat_vec", "MMV"),
                   ("rms_norm", "norm"), ("get_rows", "get_rows"), ("cpy", "copy"), ("bin_bcast", "elementwise")):
        if key in n: return c
    return "other"
print(f"turn window {W:.2f} s")
for dev in (0, 1):
    c = collections.Counter(); iv = sorted((s, e) for s, e, d, n in T if d == dev)
    for s, e, d, n in T:
        if d == dev: c[cat(n)] += (e - s) / 1e9
    busy = 0; cs, ce = iv[0]
    for s, e in iv[1:]:
        if s > ce: busy += ce - cs; cs, ce = s, e
        else: ce = max(ce, e)
    busy += ce - cs
    print(f" GPU{dev}: busy {busy/1e9:.2f} s, idle {W - busy/1e9:.2f} s | " + "  ".join(f"{k} {v:.2f}" for k, v in c.most_common(7)))
