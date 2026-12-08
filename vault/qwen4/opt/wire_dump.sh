#!/usr/bin/env bash
# dump of the all-reduce inputs of device DDEV (0) for opt/wire_stats.py: every node whose name contains ffn_moe_out,
# linear_attn_out or attn_output, the 1st and the (EVERY+1)-th ubatch (default 200 = ~102K tokens into the prompt).
# CUDA graphs are off for the dump, so the speed of this run means nothing.
Q=$MODELS_DIR/qwen4; D=$Q/results; L=$D/perf_1m.txt; P=$Q/prompts/dump; B=${SBIN:-$Q/bin_wip_t35_ur}
pgrep -x llama-server >/dev/null && { echo "[$(date +%T)] WIRE DUMP: a server is already running, not started" >> $L; exit 1; }
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
S="GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64 LLAMA_QSA_SPLIT_INDEXER=2"
DU="GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DUMP_NAME=ffn_moe_out,linear_attn_out,attn_output GGML_CUDA_DUMP_FILE=$P/wire_dev${DDEV:-0}.bin GGML_CUDA_DUMP_EVERY=${EVERY:-200} GGML_CUDA_DUMP_MAX=2 GGML_CUDA_DUMP_DEV=${DDEV:-0}"
rm -f $P/wire_dev${DDEV:-0}.bin
echo "[$(date +%T)] WIRE DUMP start dev ${DDEV:-0}" >> $L
CTX=400000 CFGS=tnsx PBIN=$B NMAX=0 XENV="$X $U $S $DU" XARGS="-ub 512" $Q/perf_1m.sh
echo "[$(date +%T)] WIRE DUMP DONE $(ls -la $P | awk 'NR>1 && $5>4096{print $9, $5}' | tr '\n' ' ') gpu: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,gpu_recovery_action --format=csv,noheader | tr '\n' ';')" >> $L
