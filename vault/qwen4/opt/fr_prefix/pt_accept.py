import json, sys, time, urllib.request
# pt_accept.py URL OUT: temp-0 chat completions on held-in Portuguese prompts, MTP draft acceptance and wall time
url = sys.argv[1]; ps = [p for p in json.load(open("$MODELS_DIR/qwen4/opt/fr_prefix/prompts.json", encoding="utf-8"))][:26]
dn = da = pred = 0; t0 = time.time()
for p in ps:
    body = {"messages": [{"role": "user", "content": p}], "max_tokens": 256, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=300)); t = r.get("timings", {})
    dn += t.get("draft_n", 0); da += t.get("draft_n_accepted", 0); pred += t.get("predicted_n", 0)
print(json.dumps({"prompts": len(ps), "pred": pred, "draft": dn, "accepted": da, "rate": round(da / max(dn, 1), 4), "wall_s": round(time.time() - t0, 2)}))
