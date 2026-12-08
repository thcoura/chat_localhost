import json, urllib.request, sys
t=open("$MODELS_DIR/qwen4/prompts/code_300k.txt",encoding="utf-8").read()[:2000000]
d=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081/completion",data=json.dumps({"prompt":t,"n_predict":int(sys.argv[1]),"temperature":0,"id_slot":0,"cache_prompt":True}).encode(),headers={"content-type":"application/json"}),timeout=900))
print("req", d["timings"]["prompt_n"], d["timings"]["predicted_per_second"])
