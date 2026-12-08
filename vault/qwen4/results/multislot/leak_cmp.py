#!/usr/bin/env python3
"""leak_cmp.py REF.json NEW.json: compare P0 of two leak_test runs.
Exact: text, token ids, every reported logprob (bit equality of the JSON floats).
Size (positions before the first token divergence): max |dlogprob| over the candidates present in both top-20 lists,
|dlogprob| of the chosen token, truncated KLD over the reference top-20 (both distributions renormalized over the
reference candidates, a candidate missing from NEW gets NEW's smallest listed logprob)."""
import json, math, sys

a = json.load(open(sys.argv[1]))["P0"]
b = json.load(open(sys.argv[2]))["P0"]
pa, pb = a["probs"], b["probs"]
ida = [p["id"] for p in pa]
idb = [p["id"] for p in pb]
div = next((i for i in range(min(len(ida), len(idb))) if ida[i] != idb[i]), None)
upto = div if div is not None else min(len(pa), len(pb))
exact = True
maxd, maxd_chosen, klds = 0.0, 0.0, []
for i in range(upto):
    la = {c["id"]: c["logprob"] for c in pa[i]["top_logprobs"]}
    lb = {c["id"]: c["logprob"] for c in pb[i]["top_logprobs"]}
    if [c["id"] for c in pa[i]["top_logprobs"]] != [c["id"] for c in pb[i]["top_logprobs"]] or la != lb:
        exact = False
    for t in la:
        if t in lb:
            maxd = max(maxd, abs(la[t] - lb[t]))
    maxd_chosen = max(maxd_chosen, abs(pa[i]["logprob"] - pb[i]["logprob"]))
    mb = min(lb.values())
    za = sum(math.exp(v) for v in la.values())
    zb = sum(math.exp(lb.get(t, mb)) for t in la)
    k = 0.0
    for t, v in la.items():
        p = math.exp(v) / za
        q = math.exp(lb.get(t, mb)) / zb
        k += p * math.log(p / q)
    klds.append(k)
print(f"text identical: {a['content'] == b['content']}  md5 {a['md5'][:8]} vs {b['md5'][:8]}")
print(f"token ids identical: {ida == idb}  first divergence at token {div}")
print(f"all reported logprobs bit-identical (first {upto} positions): {exact and (div is None) and len(pa) == len(pb)}")
print(f"positions compared {upto}: max|dlogprob| (top-20 common) {maxd:.3e}  max|dlogprob| chosen {maxd_chosen:.3e}  "
      f"truncated KLD mean {sum(klds) / max(len(klds), 1):.3e} max {max(klds) if klds else 0:.3e}")
if div is not None:
    t = pa[div]["top_logprobs"]
    print(f"at divergence: ref top1 {t[0]['token']!r} {t[0]['logprob']:.4f} top2 {t[1]['token']!r} {t[1]['logprob']:.4f} "
          f"margin {t[0]['logprob'] - t[1]['logprob']:.4f} nat, new chose {pb[div]['token']!r}")
