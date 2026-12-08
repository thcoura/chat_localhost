#!/usr/bin/env python3
# Same rendered chat prompt through raw /completion with a seed: does it repeat? Separates endpoint from prompt.
import json, urllib.request, os
B = "http://127.0.0.1:8081"
Q = ("Find the number of ordered pairs (a,b) of positive integers with a <= 60 and b <= 60 such that "
     "a*b is divisible by 12 and a+b is divisible by 5. Put your final answer within \\boxed{}.")
def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request(B + path, data=json.dumps(body).encode(),
              headers={"content-type": "application/json"}), timeout=600))
prompt = post("/apply-template", {"messages": [{"role": "user", "content": Q}]})["prompt"]
print("rendered prompt:", repr(prompt[:60]), "...", repr(prompt[-40:]))
def comp(n=500, **kw):
    b = {"prompt": prompt, "n_predict": n, "seed": 11, "cache_prompt": False, "id_slot": 0}; b.update(kw)
    return post("/completion", b)["content"]
r = [comp() for _ in range(3)]
print("raw /completion, chat prompt, default sampling x3: common prefix", [len(os.path.commonprefix([r[0], x])) for x in r[1:]], "lengths", [len(x) for x in r])
r = [comp(temperature=0.8) for _ in range(3)]
print("raw /completion, chat prompt, temp 0.8 x3:        common prefix", [len(os.path.commonprefix([r[0], x])) for x in r[1:]], "lengths", [len(x) for x in r])
def chat(n=500, **kw):
    b = {"messages": [{"role": "user", "content": Q}], "max_tokens": n, "seed": 11, "cache_prompt": False, "id_slot": 0}; b.update(kw)
    m = post("/v1/chat/completions", b)["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + "|" + (m.get("content") or "")
r = [chat() for _ in range(3)]
print("chat endpoint x3:                                  common prefix", [len(os.path.commonprefix([r[0], x])) for x in r[1:]], "lengths", [len(x) for x in r])
r = [chat(reasoning_effort="off") for _ in range(3)]
print("chat endpoint, thinking off x3:                    common prefix", [len(os.path.commonprefix([r[0], x])) for x in r[1:]], "lengths", [len(x) for x in r])
