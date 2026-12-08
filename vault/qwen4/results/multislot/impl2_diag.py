#!/usr/bin/env python3
# item 4 diagnostic: graph rebuilds and host time in the all-agents-generating phase (after the last prompt line)
import re, sys, collections
L = open(sys.argv[1], errors="replace").read().splitlines()
last_pp = max(i for i, l in enumerate(L) if "prompt processing" in l)
W = L[last_pp + 1:]
ht = [l for l in W if "HOST_TIME n=" in l]
rf = [l for l in W if "REUSE_FAIL" in l]
ki = [l for l in W if "set_input_kpool:" in l]
print(f"lines after the last prompt line: {len(W)}, HOST_TIME prints {len(ht)}, REUSE_FAIL {len(rf)}, set_input_kpool prints {len(ki)}")
def parse(l):
    m = re.search(r"n=(\d+) avg us: between=(\d+) apply=(\d+) build=(\d+) \(rebuilt (\d+), (\d+) us each build\+compute\) wait_reads=(\d+) inputs=(\d+) compute_launch=(\d+)", l)
    return [int(x) for x in m.groups()] if m else None
P = [parse(l) for l in ht if parse(l)]
if len(P) >= 2:
    a, b = P[0], P[-1]
    dn = b[0] - a[0]
    def d(k): return (b[k]*b[0] - a[k]*a[0]) / dn
    print(f"HOST_TIME delta over {dn} decode-size ubatches: rebuilt {b[4]-a[4]} ({100*(b[4]-a[4])/dn:.1f} %), "
          f"between {d(1):.0f} us, apply {d(2):.0f}, build {d(3):.0f}, inputs {d(7):.0f}, compute_launch {d(8):.0f}")
for l in P[-3:]:
    print("  cumulative:", l)
kinds = collections.Counter()
trans = collections.Counter()
for l in rf:
    k = l.split("REUSE_FAIL", 1)[1].split(":")[0].strip()
    kinds[k] += 1
    m = re.search(r"n_tokens (\d+) -> (\d+)", l)
    if m:
        trans[(int(m.group(1)), int(m.group(2)))] += 1
print("REUSE_FAIL by kind:", dict(kinds))
print("n_tokens transitions (top 12):", trans.most_common(12))
for l in rf[:0]:
    print(l)
for l in ki[-4:]:
    print("  ", l.split("set_input_kpool:", 1)[1].strip())
