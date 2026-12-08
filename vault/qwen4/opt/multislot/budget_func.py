#!/usr/bin/env python3
"""budget_func.py OUT.jsonl [--port 8081]: functional test of the reasoning budget forcing on the chat endpoint.
Requests with reasoning_budget_tokens=300 and a fixed forced message: one alone (temperature 0), four at once on slots
0-3 (temperature 0), one alone with temperature 0.8 and seed 42 (rejection sampling of the draft draws from the RNG).
For each: md5 of reasoning and content, whether the reasoning ends with the message, and whether an answer follows."""
import argparse, hashlib, json, threading, urllib.request

MSG = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n"
PROMPT_FILE = "$MODELS_DIR/qwen4/prompts/prompt_20k.txt"


def post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


def one(port, name, prompt, slot, temp, seed, out):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 1200, "temperature": temp, "seed": seed,
            "cache_prompt": False, "id_slot": slot, "stream": False, "reasoning_budget_tokens": 300,
            "reasoning_budget_message": MSG}
    d = post(port, body)
    m = d["choices"][0]["message"]
    rc = m.get("reasoning_content") or ""
    ct = m.get("content") or ""
    tm = d.get("timings") or {}
    out.append({"name": name, "slot": slot, "temp": temp, "tokens": (d.get("usage") or {}).get("completion_tokens"),
                "finish": d["choices"][0].get("finish_reason"), "md5_reasoning": hashlib.md5(rc.encode()).hexdigest(),
                "md5_content": hashlib.md5(ct.encode()).hexdigest(),
                "reasoning_ends_with_msg": rc.rstrip().endswith(MSG.strip()), "content_chars": len(ct),
                "reasoning_tail": rc[-140:], "content_head": ct[:100], "draft_n": tm.get("draft_n"),
                "draft_n_accepted": tm.get("draft_n_accepted")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--port", type=int, default=8081)
    a = ap.parse_args()
    t = open(PROMPT_FILE, encoding="utf-8", errors="replace").read()
    ps = [t[k * 3000:k * 3000 + 3000] + "\n\nExplique em detalhe o que este trecho faz." for k in range(4)]
    res = []
    one(a.port, "alone t0", ps[0], 0, 0.0, 42, res)
    th = [threading.Thread(target=one, args=(a.port, f"four t0 p{k}", ps[k], k, 0.0, 42, res)) for k in range(4)]
    [x.start() for x in th]
    [x.join() for x in th]
    one(a.port, "alone t0.8 seed42", ps[1], 0, 0.8, 42, res)
    with open(a.out, "w") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = True
    for r in sorted(res, key=lambda r: r["name"]):
        good = r["reasoning_ends_with_msg"] and r["content_chars"] > 0
        ok &= good
        print(f"{r['name']:20s} slot {r['slot']} tokens {r['tokens']} finish {r['finish']} reasoning {r['md5_reasoning'][:8]} "
              f"content {r['md5_content'][:8]} ends_with_msg {r['reasoning_ends_with_msg']} content_chars {r['content_chars']} "
              f"draft {r['draft_n_accepted']}/{r['draft_n']} {'OK' if good else 'FAIL'}")
    print("BUDGET FUNC", "OK" if ok else "FAIL")


if __name__ == "__main__":
    main()
