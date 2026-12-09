#!/usr/bin/env python3
"""4 chat requests, slots 0..3, fixed order (STAGGER s apart), temperature 0, seed 42. Usage: d16_req.py OUT.json PORT BUDGET"""
import hashlib, json, sys, threading, time, urllib.request
OUT, PORT, BUDGET = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
STAGGER, NPRED = 0.02, 300
SRC = "$MODELS_DIR/qwen4/llama-p2p/docs/build.md"
LONG = int(__import__("os").environ.get("D16_LONG", "0"))
P = [
 "Explain step by step how a write-back cache with a dirty bit handles a read miss that evicts a dirty line. Then compare it with a write-through cache with a write buffer, and say which one gives lower average memory latency for a workload with 30 percent stores and a 5 percent miss rate. Give the reasoning with numbers: hit time 1 cycle, miss penalty 40 cycles, write buffer drain 2 cycles per store.",
 "A farmer has 120 meters of fence and wants to build a rectangular pen along a straight river, so that the side along the river needs no fence. He also wants to split the pen into three equal parts with fences perpendicular to the river. Find the dimensions that give the largest total area, show the derivative, and check the second derivative. Then say what changes if the river side costs half the price of the other fence.",
 "Write a short C function that reverses a singly linked list in place and returns the new head. Then explain the loop invariant, the complexity in time and memory, and what goes wrong if the next pointer is saved after it is overwritten. Finally give a recursive version and explain why it can overflow the stack on a list with ten million nodes.",
 "Two trains leave stations A and B, 300 km apart, at 9:00. The train from A runs at 80 km/h and the train from B at 70 km/h toward each other. A bird starts at A at 9:00 flying at 120 km/h toward the train from B, turns back on meeting it, and keeps flying between the trains until they meet. Compute when and where the trains meet and the total distance the bird flies, then explain the infinite series way of solving it.",
]
if LONG > 0:
    src = open(SRC).read()
    P = [q if (k == 0 and __import__("os").environ.get("D16_SHORT0")) else src[k*LONG:(k+1)*LONG] + "\n\n" + q for k, q in enumerate(P)]
res = [None]*4
def one(k):
    body = {"messages": [{"role": "user", "content": P[k]}], "max_tokens": NPRED, "temperature": 0.0, "seed": 42,
            "cache_prompt": False, "id_slot": k, "stream": False}
    if BUDGET > 0:
        body["reasoning_budget_tokens"] = BUDGET
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        r = json.loads(urllib.request.urlopen(req, timeout=300).read())
        m = r["choices"][0]["message"]
        text = (m.get("reasoning_content") or "") + "\n<<C>>\n" + (m.get("content") or "")
        tm = r.get("timings", {})
        res[k] = {"k": k, "ok": True, "md5": hashlib.md5(text.encode()).hexdigest(), "text": text,
                  "n": r.get("usage", {}).get("completion_tokens"), "draft_n": tm.get("draft_n"),
                  "draft_acc": tm.get("draft_n_accepted"), "wall": round(time.time()-t0, 3)}
    except Exception as e:
        res[k] = {"k": k, "ok": False, "error": str(e)}
th = []
ORDER = [int(x) for x in __import__("os").environ.get("D16_ORDER", "0,1,2,3").split(",")]
for k in ORDER:
    t = threading.Thread(target=one, args=(k,)); t.start(); th.append(t); time.sleep(STAGGER)
for t in th: t.join()
json.dump(res, open(OUT, "w"), indent=1)
for r in res:
    print(r["k"], r.get("ok"), r.get("md5"), r.get("n"), r.get("draft_n"), r.get("draft_acc"), r.get("wall"), r.get("error", ""))
