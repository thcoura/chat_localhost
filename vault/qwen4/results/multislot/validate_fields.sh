#!/usr/bin/env bash
# one /completion and one chat request on 8081, raw JSON saved for the field check of ms_bench.py
D=$MODELS_DIR/qwen4/results/multislot
P="$(head -c 3000 $MODELS_DIR/qwen4/prompts/prompt_20k.txt)

Resumo:"
python3 - "$P" <<'EOF' > $D/validate_completion.json
import json, sys, urllib.request
b = {"prompt": sys.argv[1], "n_predict": 48, "temperature": 0, "seed": 42, "cache_prompt": False, "id_slot": 2, "stream": False}
r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081/completion", data=json.dumps(b).encode(),
    headers={"content-type": "application/json"}), timeout=120)
print(r.read().decode())
EOF
python3 - "$P" <<'EOF' > $D/validate_chat.json
import json, sys, urllib.request
b = {"messages": [{"role": "user", "content": sys.argv[1]}], "max_tokens": 48, "temperature": 0, "seed": 42,
     "cache_prompt": False, "id_slot": 3, "stream": False}
r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions", data=json.dumps(b).encode(),
    headers={"content-type": "application/json"}), timeout=120)
print(r.read().decode())
EOF
for f in $D/validate_completion.json $D/validate_chat.json; do
  echo "== $f"
  python3 -c "
import json,sys
d=json.load(open('$f'))
def keys(o,p=''):
    for k,v in o.items():
        if isinstance(v,dict): keys(v,p+k+'.')
        elif isinstance(v,list) and v and isinstance(v[0],dict): keys(v[0],p+k+'[0].')
        elif k not in ('content','reasoning_content','prompt','generation_settings'): print(' ',p+k,'=',str(v)[:70])
keys(d)
"
done
