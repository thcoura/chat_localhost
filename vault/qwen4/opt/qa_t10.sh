#!/usr/bin/env bash
# QA 977K of tensor t10 as shipped (bin_wip_t27_ur, -ub 512, shared cuBLAS handle, MTP ubatch 64), 2 lanes then 3 lanes
Q=$MODELS_DIR/qwen4; D=$Q/results; B=$Q/bin_wip_t27_ur
for p in $(ps -eo pid,args | grep -E "bash .*opt/goal_mq2.sh|opt/pp977.sh|qwen4/perf_1m.sh" | grep -v grep | awk '{print $1}'); do kill $p; done
SP=$(pgrep -x llama-server); [ -n "$SP" ] && kill -INT $SP; for i in $(seq 1 40); do pgrep -x llama-server >/dev/null || break; sleep 1; done
echo "[$(date +%T)] GMQ2 stopped by the t10 QA: $(cat $D/goal_soak.txt 2>/dev/null | cut -d: -f4-)" >> $D/pp977.txt
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
S="GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64"
. <(sed -n '/^T5=(/p; /^F=(/p' $Q/opt/pp977.sh)
cd $Q
for n in ${QALANES:-2 3}; do
  echo "--- QA 977K TENSOR t10 (-ub 512, $n lanes) bin_wip_t27_ur $(date +%T)" >> results/qa_1m.txt
  n0=$(wc -l < results/qa_1m.jsonl 2>/dev/null || echo 0)
  env "${T5[@]}" GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200 $U $S LLAMA_SPLIT_LANES=$n QBIN=$B QARGS="-ub 512 --backend-sampling" ./qa_1m.sh > results/qa_t10_l$n.out 2>&1
  tail -n +$((n0+1)) results/qa_1m.jsonl > results/qa_1m_t10_l$n.jsonl
  SP=$(pgrep -x llama-server); [ -n "$SP" ] && kill -INT $SP; for i in $(seq 1 40); do pgrep -x llama-server >/dev/null || break; sleep 1; done
  echo "QA t10 $n lanes: $(python3 opt/qa_keys.py results/qa_1m_t10_l$n.jsonl | cut -c1-260) | H2 codes $(python3 -c "
import json,re
r={json.loads(l)['id']:json.loads(l) for l in open('results/qa_1m_t10_l$n.jsonl')}
print(len(set(re.findall(r'[0-9A-F]{8}', r['H2']['answer']))), 'H1 codes', len(set(re.findall(r'[0-9A-F]{8}', r['H1']['answer']))), 'errors', sum(1 for x in r.values() if x['error'] not in (None,'None')))")" >> $D/perf_1m.txt
done
echo "QA T10 DONE" >> $D/perf_1m.txt
(GBIN=$B MAXSOAK=40 nohup $Q/opt/goal_mq2.sh > $D/goal_mq2.out 2>&1 &)
