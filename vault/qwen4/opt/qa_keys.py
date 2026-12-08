#!/usr/bin/env python3
"""qa_keys.py <qa.jsonl> [more.jsonl ...]: automatic count of the expected keys (questions.json, field "chave") found
in each answer. A key counts when every number in it appears in the answer (decimal comma or point), or, for a key
without numbers, when its longest word does. Coarse: use it to compare runs with each other, not as the final grade."""
import json, re, sys, unicodedata
Q = json.load(open("$MODELS_DIR/p2p_dual_rtx5080/longctx/stress/questions.json"))
def norm(s):
    s = unicodedata.normalize("NFKD", s.lower()); s = "".join(c for c in s if not unicodedata.combining(c))
    return s.replace(" ", " ").replace(" ", " ")
def nums(s): return [x.replace(",", ".").rstrip(".") for x in re.findall(r"\d+(?:[.,]\d+)*", s)]
def has(key, ans):
    a = norm(ans); an = set(nums(a)); kn = nums(key)
    if kn: return all(n in an or n in a.replace(",", ".") for n in kn)
    w = sorted(re.findall(r"[a-z0-9_\-]{4,}", norm(key)), key=len, reverse=True)
    return bool(w) and w[0] in a
for f in sys.argv[1:]:
    rows = {}
    for l in open(f):
        r = json.loads(l); rows[r["id"]] = r
    tot = got = 0; miss = []
    for q in Q:
        r = rows.get(q["id"]); ans = (r or {}).get("answer") or ""
        for k in q["chave"]:
            tot += 1
            if has(k, ans): got += 1
            else: miss.append(q["id"])
    # only the question ids: the key texts come from the private question set
    print(f"{f.split('/')[-1]}: {got}/{tot} keys, {len(rows)} answers, missing in: {', '.join(sorted(set(miss)))}")
