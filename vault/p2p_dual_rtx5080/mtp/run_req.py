import json, sys, time, hashlib, urllib.request, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import PROMPTS
cfg = sys.argv[1]; D = os.path.dirname(os.path.abspath(__file__)); os.makedirs(f"{D}/resp", exist_ok=True)
runs = [(k, 0.0) for k in PROMPTS] + [("code", 1.0), ("edit", 1.0)]
for name, temp in runs:
    p = PROMPTS[name]
    body = {"model": "x", "max_tokens": p["max_tokens"], "temperature": temp, "seed": 1, "id_slot": 0, "cache_prompt": False,
            "messages": [{"role": "user", "content": p["content"]}]}
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
                      data=json.dumps(body).encode(), headers={"content-type": "application/json"}), timeout=3600))
    except Exception as e:
        print(f"[{time.strftime('%F %T')}] {cfg} {name} t={temp} FAIL {e}", flush=True); continue
    json.dump(d, open(f"{D}/resp/{cfg}_{name}_t{temp}.json", "w"))
    t = d["timings"]; m = d["choices"][0]["message"]
    txt = (m.get("reasoning_content") or "") + "\n#\n" + (m.get("content") or "")
    acc = f"draft={t.get('draft_n','-')} acc={t.get('draft_n_accepted','-')}"
    print(f"[{time.strftime('%F %T')}] {cfg} {name} t={temp} prompt_n={t['prompt_n']} pp={t['prompt_per_second']:.0f} "
          f"gen_n={t['predicted_n']} tg={t['predicted_per_second']:.2f} {acc} md5={hashlib.md5(txt.encode()).hexdigest()[:8]}", flush=True)
