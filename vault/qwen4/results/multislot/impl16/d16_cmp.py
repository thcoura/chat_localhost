#!/usr/bin/env python3
"""Compare the D16 event logs of two server runs. Usage: d16_cmp.py LOG_A LOG_B"""
import re, sys
def parse(path):
    ev = []          # ordered events: (kind, slot or None, payload)
    smpl2slot = {}
    for line in open(path, errors="replace"):
        i = line.find("D16 ")
        if i < 0:
            continue
        s = line[i:].strip()
        p = s.split()
        k = p[1]
        if k == "L":
            d = dict(x.split("=") for x in p[2:]); smpl2slot[d["smpl"]] = int(d["slot"]); ev.append(("L", int(d["slot"]), s))
        elif k == "S":
            slot = smpl2slot.get(p[2], -1)
            d = dict(x.split("=", 1) for x in p[3:])
            ev.append(("S", slot, d))
        elif k == "B":
            ev.append(("B", None, " ".join(p[2:])))
        elif k == "A":
            d = dict(x.split("=") for x in p[2:]); ev.append(("A", int(d["slot"]), d))
        elif k == "D":
            d = dict(x.split("=") for x in p[2:]); ev.append(("D", int(d["seq"]), d))
        else:
            ev.append((k, None, " ".join(p[2:])))
    return ev
A, B = parse(sys.argv[1]), parse(sys.argv[2])
def stats(ev, name):
    S = [e for e in ev if e[0] == "S"]
    m = {}
    for e in S: m[e[2]["m"]] = m.get(e[2]["m"], 0) + 1
    eq0 = sum(1 for e in S if e[2].get("eq") == "0")
    eq1 = sum(1 for e in S if e[2].get("eq") == "1")
    print(f"{name}: S lines {len(S)} paths {m} full-vs-cand top20 equal {eq1} differ {eq0}; B {sum(1 for e in ev if e[0]=='B')}; D {sum(1 for e in ev if e[0]=='D')}; A {sum(1 for e in ev if e[0]=='A')}")
stats(A, "A"); stats(B, "B")
# first divergence of the B (batch composition) sequence
bA = [e[2] for e in A if e[0] == "B"]; bB = [e[2] for e in B if e[0] == "B"]
for i, (x, y) in enumerate(zip(bA, bB)):
    if x != y:
        print(f"first differing batch #{i}:\n  A: {x[:400]}\n  B: {y[:400]}")
        for j in range(max(0, i-3), i):
            print(f"  same batch #{j}: {bA[j][:300]}")
        break
else:
    print(f"batches identical over the first {min(len(bA), len(bB))}")
# per slot: first S line with a different hash or token
for slot in range(4):
    sA = [e[2] for e in A if e[0] == "S" and e[1] == slot]; sB = [e[2] for e in B if e[0] == "S" and e[1] == slot]
    for i, (x, y) in enumerate(zip(sA, sB)):
        if x["ch"] != y["ch"] or x["id"] != y["id"]:
            print(f"slot {slot}: first differing sample #{i} of {len(sA)}/{len(sB)}\n  A: {x}\n  B: {y}")
            break
    else:
        print(f"slot {slot}: samples identical over {min(len(sA), len(sB))} ({len(sA)}/{len(sB)})")
# global event-order view: index of first event (any kind, D/A/S/B) that differs
def key(e):
    if e[0] == "S": return ("S", e[1], e[2]["ch"], e[2]["id"], e[2]["idx"])
    if e[0] in ("D", "A"): return (e[0], e[1], tuple(sorted(e[2].items())))
    return (e[0], e[1], e[2])
fa = [e for e in A if e[0] in ("S", "B", "D", "A")]; fb = [e for e in B if e[0] in ("S", "B", "D", "A")]
for i, (x, y) in enumerate(zip(fa, fb)):
    if key(x) != key(y):
        print(f"first differing event #{i}:")
        for j in range(max(0, i-12), min(i+6, len(fa), len(fb))):
            print(f"  {j:6d} {'==' if key(fa[j])==key(fb[j]) else '!='} A:{str(fa[j])[:170]}\n  {'':9s}B:{str(fb[j])[:170]}")
        break
