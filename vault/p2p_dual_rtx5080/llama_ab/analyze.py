#!/usr/bin/env python3
"""analyze.py: table of llama-bench results for every block/config, from bench_*.json.

For each (block, config, test, depth): mean tok/s, std dev, coefficient of variation, n samples.
Then, per block: speed of each config relative to L (layer split) and the L vs L_again drift.
Usage: python3 analyze.py [block_dir ...]   (default: every B* directory here)
"""
import json, sys, glob, os, re, statistics as st

here = os.path.dirname(os.path.abspath(__file__))
blocks = sys.argv[1:] or sorted(d for d in glob.glob(os.path.join(here, "B*")) if os.path.isdir(d))
rows = {}
for b in blocks:
    for f in sorted(glob.glob(os.path.join(b, "bench_*.json"))):
        cfg = os.path.basename(f)[6:-5]
        try:
            # NCCL_DEBUG text went to stdout in block 1, interleaved with the JSON, sometimes glued to the
            # end of a JSON line ("  }system:41914:..."): keep only what precedes the NCCL text on each line
            cut = re.compile(r"(\[20\d\d-\d\d-\d\d |system:\d+:\d+ )")
            data = json.loads("".join(cut.split(l)[0] + ("\n" if cut.search(l) else "") for l in open(f)))
        except Exception as e:
            print(f"# {f}: unreadable ({e})"); continue
        for r in data:
            test = f"pp{r['n_prompt']}" if r["n_prompt"] else f"tg{r['n_gen']}"
            s = r.get("samples_ts") or [r["avg_ts"]]
            rows[(os.path.basename(b), cfg, test, r["n_depth"])] = s

print(f"{'block':<10} {'config':<9} {'test':<6} {'depth':>6} {'mean t/s':>10} {'sd':>8} {'cv%':>6} {'n':>3}")
for k in sorted(rows):
    s = rows[k]; m = st.mean(s); sd = st.stdev(s) if len(s) > 1 else 0.0
    print(f"{k[0]:<10} {k[1]:<9} {k[2]:<6} {k[3]:>6} {m:>10.2f} {sd:>8.2f} {100*sd/m:>6.2f} {len(s):>3}")

print("\nrelative to L in the same block (mean ratio; |diff| < 2 sd of L counted as noise):")
for k in sorted(rows):
    b, cfg, test, depth = k
    if cfg == "L": continue
    base = rows.get((b, "L", test, depth))
    if not base: continue
    m, mb = st.mean(rows[k]), st.mean(base); sdb = st.stdev(base) if len(base) > 1 else 0
    tag = "noise" if abs(m - mb) < 2 * sdb else ("FASTER" if m > mb else "slower")
    print(f"  {b:<10} {cfg:<9} {test:<6} d={depth:<6} {m/mb:6.3f}x  ({m:.2f} vs {mb:.2f})  {tag}")

print("\nacross blocks, same config (vs first block listed):")
names = sorted({k[0] for k in rows})
for cfg in sorted({k[1] for k in rows}):
    for test in sorted({k[2] for k in rows}):
        for depth in sorted({k[3] for k in rows}):
            vals = [(b, rows.get((b, cfg, test, depth))) for b in names]
            vals = [(b, v) for b, v in vals if v]
            if len(vals) < 2: continue
            m0 = st.mean(vals[0][1])
            print(f"  {cfg:<9} {test:<6} d={depth:<6} " + "  ".join(f"{b}={st.mean(v):.2f} ({st.mean(v)/m0:.3f}x)" for b, v in vals))
