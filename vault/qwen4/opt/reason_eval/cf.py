#!/usr/bin/env python3
"""Counterfactual for the runs that reached the reasoning budget: the same reasoning text, continued WITHOUT the
wind-down cue for the tokens left up to the total limit (free continuation). usage: cf.py RUNS.jsonl OUT.jsonl"""
import json, os, sys, time, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_eval import post, extract, PROMPT, CUE_MARK, load_problems

src, out = sys.argv[1], sys.argv[2]
LEFT = int(os.environ.get("CF_TOKENS", 4096))
probs = {(p["set"], p["id"]): p for p in load_problems()}
done = set()
if os.path.exists(out):
    done = {(r["arm"], r["set"], r["id"], r["rep"]) for r in map(json.loads, open(out, encoding="utf-8"))}
hits = [r for r in map(json.loads, open(src, encoding="utf-8")) if r.get("hit") and (r["arm"], r["set"], r["id"], r["rep"]) not in done]
print(f"[{time.strftime('%H:%M:%S')}] CF START hit runs to continue: {len(hits)} (already done {len(done)}), {LEFT} tokens each", flush=True)
THINK_END = post("/tokenize", {"content": "</think>", "parse_special": True})["tokens"]
assert len(THINK_END) == 1, THINK_END
THINK_END = THINK_END[0]
lock = threading.Lock(); it = iter(hits); fout = open(out, "a", encoding="utf-8"); n = [0, 0]

def worker():
    while True:
        with lock:
            r = next(it, None)
        if r is None:
            return
        p = probs[(r["set"], r["id"])]
        prefix = r["reasoning"].split(CUE_MARK)[0]
        if prefix.endswith("\n\n"):
            prefix = prefix[:-2]
        try:
            tpl = post("/apply-template", {"messages": [{"role": "user", "content": PROMPT + p["problem"]}], "reasoning_effort": r["arm"]})["prompt"]
            assert f"Reasoning effort is set to {r['arm']}." in tpl and tpl.endswith("<think>"), tpl[:80]
            d = post("/completion", {"prompt": tpl + prefix, "n_predict": LEFT, "seed": r["seed"] + 777777, "cache_prompt": False,
                                     "return_tokens": True})
            toks = d["tokens"]
            # the end-of-thinking tag is a special token and is not printed in the text: find it by id
            closed = THINK_END in toks
            answer_text = post("/detokenize", {"tokens": toks[len(toks) - toks[::-1].index(THINK_END):]})["content"] if closed else ""
        except Exception as e:  # noqa: BLE001
            with lock:
                print(f"[{time.strftime('%H:%M:%S')}] ERROR {r['arm']} {r['set']} {r['id']} rep{r['rep']}: {repr(e)[:160]}", flush=True)
            continue
        text = d["content"]
        ans, how = extract(answer_text) if closed else (None, "still thinking")
        rec = {"arm": r["arm"], "set": r["set"], "id": r["id"], "rep": r["rep"], "gold": r["gold"], "cue_correct": r["correct"],
               "closed": closed, "answer": ans, "how": how, "correct": ans == r["gold"], "tokens": d["tokens_predicted"],
               "prefix_tokens": d["tokens_evaluated"], "stop": d.get("stop_type"), "text": text}
        with lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
            n[0] += 1; n[1] += rec["correct"]
            print(f"[{time.strftime('%H:%M:%S')}] {n[0]}/{len(hits)} {r['arm']:5s} {r['set']} id={r['id']} rep{r['rep']} prefix={rec['prefix_tokens']} "
                  f"closed={closed} tokens={rec['tokens']} ans={ans} gold={r['gold']} no-cue {'ok' if rec['correct'] else 'WRONG'} | with cue {'ok' if r['correct'] else 'WRONG'}", flush=True)

th = [threading.Thread(target=worker) for _ in range(4)]
[x.start() for x in th]; [x.join() for x in th]
print(f"[{time.strftime('%H:%M:%S')}] CF DONE continued={n[0]} correct_without_cue={n[1]}", flush=True)
