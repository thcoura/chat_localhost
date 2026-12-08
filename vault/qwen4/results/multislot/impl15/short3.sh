#!/usr/bin/env bash
# impl15 diagnosis after the decision run: 4 agents, short context (ms_bench, 4 x ~2K-token prompts, 1000 tokens each),
# t86_ur with the decision-run keys: switch off, device call numbers only (GGML_CUDA_AR_DEV_SEQ=1), full switch.
Q=$MODELS_DIR/qwen4; O=$Q/results/multislot/impl15
K="BIN=$Q/bin_wip_t86_ur LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1 LLAMA_KPOOL_SLOT_DIAG=1 LLAMA_DECODE_PREP=1 LLAMA_KPOOL_DEVTAB_BATCH=1 GGML_SCHED_INPUT_PACK=1 GGML_BACKEND_SYNC_SKIP_IDLE=1 LLAMA_PLE_PREFETCH_SKIP_SMALL=16 LLAMA_HOST_READ_EVENT_SMALL_UBATCH=16"
export BENCH_ARGS="--n 4 --npredict 1000 --no-solo"
for v in off seq grp; do
  pgrep -x llama-server >/dev/null && { echo "server running, stop"; exit 1; }
  case $v in off) X="";; seq) X="GGML_CUDA_AR_DEV_SEQ=1";; grp) X="GGML_META_AR_GRAPH=1";; esac
  timeout 400 bash $Q/opt/multislot/ms_run.sh i15s_$v $K $X -- -t 1 -tb 1 > $O/short_$v.out 2>&1
  echo "[$(date +%T)] $v rc=$? $(grep -E '^4 ' $O/short_$v.out | head -1)"
  sp=$(pgrep -x llama-server); [ -n "$sp" ] && { kill -INT $sp; for i in $(seq 1 120); do kill -0 $sp 2>/dev/null || break; sleep 1; done; }
done
echo "SHORT3 DONE $(date +%s)"
