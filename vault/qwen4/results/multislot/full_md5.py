#!/usr/bin/env python3
"""full_md5.py A.jsonl B.jsonl: per (round, prompt) md5, tokens, draft, and first differing character."""
import json, sys
def load(p):
    return {(d["round"], d["prompt"]): d for d in map(json.loads, open(p)) if d.get("type") == "request"}
a, b = load(sys.argv[1]), load(sys.argv[2])
for k in sorted(a):
    x, y = a[k], b.get(k, {})
    same = x.get("md5") == y.get("md5")
    i = None
    if not same and x.get("text") is not None and y.get("text") is not None:
        i = next((j for j in range(min(len(x["text"]), len(y["text"]))) if x["text"][j] != y["text"][j]), min(len(x["text"]), len(y["text"])))
    print(f"round {k[0]} prompt {k[1]}: {x.get('md5','-')[:8]} {y.get('md5','-')[:8]} {'SAME' if same else 'DIFF at char ' + str(i)}"
          f"  tokens {x.get('tokens')}/{y.get('tokens')} draft {x.get('draft_n_accepted')}/{x.get('draft_n')} vs {y.get('draft_n_accepted')}/{y.get('draft_n')}")
