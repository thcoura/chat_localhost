#!/usr/bin/env python3
"""decode_kernels.py <sqlite>: kernel time per GPU during the decode phase only (from the first flash_attn_ext_vec
launch, which only decode uses, to the end). Prints per-token time split by kernel name."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1])
S = dict(db.execute("select id, value from StringIds"))
K = [(d, s, e, S.get(n, str(n)), gx, gy, gz) for d, s, e, n, gx, gy, gz in db.execute(
    "select deviceId,start,end,demangledName,gridX,gridY,gridZ from CUPTI_ACTIVITY_KIND_KERNEL")]
t0 = max(e for d, s, e, n, *_ in K if "mul_mat_q<" in n)  # prefill ends with the last batched (MMQ) matmul
dec = [k for k in K if k[1] >= t0]
t1 = max(k[2] for k in dec)
ntok = sum(1 for k in dec if "flash_attn_ext_vec" in k[3]) / 16  # 16 attention layers per token
print(f"decode window {(t1-t0)/1e6:.1f} ms, ~{ntok:.0f} tokens, {(t1-t0)/1e6/ntok:.2f} ms/token")
for dev in sorted(set(k[0] for k in dec)):
    tot = collections.Counter(); cnt = collections.Counter(); grid = {}
    for d, s, e, n, gx, gy, gz in dec:
        if d == dev:
            key = n.split("(")[0][:110]; tot[key] += e - s; cnt[key] += 1; grid[key] = (gx, gy, gz)
    busy = sum(tot.values())
    print(f"GPU{dev}: kernel time {busy/1e6/ntok:.2f} ms/token")
    for key, v in tot.most_common(10):
        print(f"   {v/1e6/ntok:6.2f} ms/tok  n/tok={cnt[key]/ntok:5.1f} grid={grid[key]}  {key}")
