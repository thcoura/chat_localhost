#!/usr/bin/env python3
"""prefill_v7.py <sqlite> <prompt_n> [split=tensor|layer] [mtp=0|1]
Per-GPU kernel time by category over the prefill window (first mul_mat_q to last kernel), idle share, memcpy,
and achieved throughput of FA and MMQ against the measured mma peaks of the RTX 5080 (cuda_tests/mmapeak.log).
FLOP model: attention 4*d_head*n_head*L per token per layer at depth L (causal, sum = N^2/2), 16 layers (+1 for MTP);
linear = 2 * 24.353e9 per token (+2 * 0.425e9 for MTP), counted from the GGUF (embeddings/output excluded)."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); N = int(sys.argv[2])
split = sys.argv[3] if len(sys.argv) > 3 else "tensor"; mtp = int(sys.argv[4]) if len(sys.argv) > 4 else 0
S = dict(db.execute("select id, value from StringIds"))
K = [(d, s, e, S.get(n, str(n))) for d, s, e, n in db.execute("select deviceId,start,end,demangledName from CUPTI_ACTIVITY_KIND_KERNEL")]
t0 = min(s for _, s, _, n in K if "mul_mat_q" in n); t1 = max(e for _, _, e, _ in K); W = (t1 - t0) / 1e9


def cat(n):
    for key, c in (("flash_attn_ext_f16", "FA"), ("flash_attn", "FA aux"), ("mul_mat_q", "MMQ"), ("quantize_mmq", "MMQ"),
                   ("gated_delta", "GDN"), ("ssm_conv", "GDN"), ("ggml_cuda_ar", "all-reduce"), ("mul_mat_vec", "MMV"),
                   ("dequantize", "dequant"), ("cpy", "copy"), ("concat", "copy"), ("rms_norm", "norm"), ("unary", "act"),
                   ("bin_bcast", "elementwise"), ("rope", "rope"), ("fwht", "fwht"), ("get_rows", "get_rows")):
        if key in n:
            return c
    return "other"


att = 4 * 256 * 24 * N * N / 2 * (16 + mtp)              # total FLOP, both GPUs
lin = 2 * (24.353e9 + 0.425e9 * mtp) * N
PK = {"fa": 2 / (1 / 135.3 + 1 / 270.5), "s8": 540.9}     # TFLOPS per GPU at 3142 MHz (KQ f32 acc, VKQ f16 acc)
print(f"{sys.argv[1].split('/')[-1]}  N={N}  window {W:.1f} s  ({N / W:.0f} tok/s incl. trace overhead)")
mem = collections.defaultdict(float)
try:
    for d, s, e, k in db.execute("select deviceId,start,end,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY"):
        if s >= t0: mem[(d, k)] += (e - s) / 1e9
except Exception:
    pass
for dev in sorted(set(k[0] for k in K)):
    tot = collections.Counter(); iv = []
    for d, s, e, n in K:
        if d == dev and s >= t0:
            tot[cat(n)] += (e - s) / 1e9; iv.append((s, e))
    iv.sort(); busy = 0; cs, ce = iv[0]
    for s, e in iv[1:]:
        if s > ce: busy += ce - cs; cs, ce = s, e
        else: ce = max(ce, e)
    busy = (busy + ce - cs) / 1e9
    share = 0.5 if split == "tensor" else None
    print(f" GPU{dev}: busy {busy:.1f} s ({100 * busy / W:.0f} %), idle {W - busy:.1f} s")
    for c, v in tot.most_common():
        print(f"   {c:12s} {v:7.2f} s  {100 * v / W:4.1f} %")
    if share:
        print(f"   FA  {att * share / tot['FA'] / 1e12:6.1f} TFLOPS = {100 * att * share / tot['FA'] / 1e12 / PK['fa']:.0f} % of {PK['fa']:.0f}"
              f"   MMQ {lin * share / tot['MMQ'] / 1e12:6.1f} TOPS = {100 * lin * share / tot['MMQ'] / 1e12 / PK['s8']:.0f} % of {PK['s8']:.0f}")
    m = {k: v for (d, k), v in mem.items() if d == dev}
    if m: print("   memcpy by kind (s):", {k: round(v, 2) for k, v in m.items()})
if split == "layer":
    fa = sum((e - s) for d, s, e, n in K if s >= t0 and "flash_attn_ext_f16" in n) / 1e9
    mq = sum((e - s) for d, s, e, n in K if s >= t0 and cat(n) == "MMQ") / 1e9
    print(f" both GPUs: FA {att / fa / 1e12:.1f} TFLOPS/GPU-busy-s ({100 * att / fa / 1e12 / PK['fa']:.0f} %), "
          f"MMQ {lin / mq / 1e12:.1f} TOPS ({100 * lin / mq / 1e12 / PK['s8']:.0f} %)")
