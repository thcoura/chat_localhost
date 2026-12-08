import json, random, sys, time, urllib.request

target = int(sys.argv[1])          # tokens alvo
depth = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
URL = "http://localhost:8080"
random.seed(target)

words = ("the river runs past old stone walls where merchants traded grain salt and copper "
         "while children watched boats drift slowly under bridges built centuries ago").split()

def tok_count(text):
    req = urllib.request.Request(URL + "/tokenize", data=json.dumps({"content": text}).encode(),
                                 headers={"content-type": "application/json"})
    return len(json.load(urllib.request.urlopen(req))["tokens"])

para = " ".join(random.choice(words) for _ in range(2000)) + ".\n"
per = tok_count(para)
n = max(1, (target - 200) // per)
paras = [" ".join(random.choice(words) for _ in range(2000)) + ".\n" for _ in range(n)]
code = f"{random.randint(100000, 999999)}"
needle = f"\nIMPORTANT FACT: the secret vault code is {code}.\n"
paras.insert(int(n * depth), needle)
hay = "".join(paras)
q = "\n\nWhat is the secret vault code mentioned in the text above? Answer with the number only."

body = {"model": "qwen3.8-27b", "max_tokens": 4000,
        "messages": [{"role": "user", "content": hay + q}]}
t = time.time()
req = urllib.request.Request(URL + "/v1/messages", data=json.dumps(body).encode(),
                             headers={"content-type": "application/json", "x-api-key": "x"})
d = json.load(urllib.request.urlopen(req, timeout=36000))
dt = time.time() - t
text = "".join(c.get("text", "") for c in d["content"] if c["type"] == "text")
print(f"target={target} depth={depth} usage={d['usage']} expected={code} "
      f"got={text.strip()!r} ok={code in text} secs={dt:.0f}", flush=True)
