#!/usr/bin/env python3
"""qa_grade.py <answers.jsonl> [questions.json]: quick key check of the long-context QA answers.
For each question, every key ('chave') is reduced to its numbers (and, without numbers, to its words of 5+ letters)
and searched in the normalized answer. Prints hits/keys per question; a miss is a candidate for manual review,
never a verdict (paraphrase and unit changes give false negatives)."""
import json, re, sys, unicodedata

def norm(s):
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.replace(".", ",") if False else s

def nums(s):
    return [n.replace(".", ",") for n in re.findall(r"\d+(?:[.,]\d+)?", s)]

def hit(key, ans):
    a = norm(ans).replace(".", ",")
    ks = nums(key)
    if ks:
        return all(k in a for k in ks)
    words = [w for w in re.findall(r"[a-z]{5,}", norm(key))]
    return all(w in a for w in words) if words else True

qf = sys.argv[2] if len(sys.argv) > 2 else "$MODELS_DIR/p2p_dual_rtx5080/longctx/stress/questions.json"
qs = {q["id"]: q for q in json.load(open(qf, encoding="utf-8"))}
tot_h = tot_k = 0
for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line)
    q = qs.get(r.get("id"))
    if not q:
        continue
    keys = q.get("chave", [])
    hs = [hit(k, r.get("answer", "")) for k in keys]
    tot_h += sum(hs); tot_k += len(keys)
    miss = [k for k, h in zip(keys, hs) if not h]
    print(f"{r['id']:4s} {sum(hs)}/{len(keys)} finish={r.get('finish')} " + ("| falta: " + " ; ".join(miss) if miss else ""))
print(f"total {tot_h}/{tot_k}")
