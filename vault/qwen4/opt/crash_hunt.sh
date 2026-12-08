#!/usr/bin/env bash
# t7 crash (Xid 31, illegal memory access at 546K): is the short CUDA graph eviction period the cause?
# 1 run with the period at its minimum (100 ms), then 3 runs with the default period (10 s), 977K prefill each
Q=$MODELS_DIR/qwen4; B=$Q/bin_wip_t13
X="GGML_CUDA_TOP_K_SAMPLE=1 GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128"
PNAME=hunt_ev100 PBIN=$B NPRED=64 PARGS="-ub 512 --backend-sampling" XENV="$X GGML_CUDA_GRAPH_EVICT_MS=100" $Q/opt/pp977.sh
for r in 1 2 3; do
  PNAME=hunt_noev_$r PBIN=$B NPRED=64 PARGS="-ub 512 --backend-sampling" XENV="$X" $Q/opt/pp977.sh
done
echo "[$(date +%T)] CRASH HUNT DONE xid31 in the last 20 min: $(journalctl -k --since '20 min ago' --no-pager 2>/dev/null | grep -c 'Xid.*: 31,')" >> $Q/results/pp977.txt
