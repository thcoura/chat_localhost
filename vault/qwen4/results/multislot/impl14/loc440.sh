#!/usr/bin/env bash
# impl14: locate the single-request prefill regression of the bundle (977K 9093 -> 8861 tok/s, growing with the context:
# progress t at n_tokens=401408 base 42.32 s, bundle 43.13 s). One ~440K-token prefix of ctx1m/context.txt, NGEN=1, the
# pp977 configuration of impl3_q977.sh, t82, with one bundle part off per step. Read t at n_tokens=401408.
Q=$MODELS_DIR/qwen4; D=$Q/results/multislot; O=$D/impl14; B=$Q/bin_wip_t82_ur
say() { echo "[$(date +%T)] $*"; }
ON="LLAMA_LANE_MIXED=1 LLAMA_MTP_PROMPT_TAIL_SEQ=1 LLAMA_SERVER_GEN_PROMPT_UB=1 LLAMA_MIXED_ASYNC=1 LLAMA_SERVER_PROMPT_ORDER=1 GGML_CUDA_AR_KERNEL_GPU_WAIT=1 LLAMA_SERVER_CTX_GUARD=1"
NEW="LLAMA_SPLIT_GEN_ALONE=8 GGML_META_LANE_SEQ=1"
P12="LLAMA_DECODE_PREP=1 LLAMA_KPOOL_DEVTAB_BATCH=1"
T16="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1 LLAMA_KPOOL_COMPACT=1 LLAMA_SPLIT_LANES=4"
for s in ${STEPS:?}; do
  pgrep -x llama-server >/dev/null && { say "a server is running before $s, stopped"; exit 1; }
  EV=2; PK=1; SK=1; PL=16; TS=16; PA="-ub 512 --backend-sampling -t 1 -tb 8"
  case $s in
    noev) EV=0;; nopack) PK=0;; noskip) SK=0;; nople) PL=0;; base) EV=0; PK=0; SK=0; PL=0; TS=0; PA="-ub 512 --backend-sampling";;
  esac
  BU="GGML_SCHED_INPUT_PACK=$PK GGML_BACKEND_SYNC_SKIP_IDLE=$SK LLAMA_PLE_PREFETCH_SKIP_SMALL=$PL GGML_SCHED_HOST_READ_EVENT=$EV LLAMA_THREADS_SMALL_UBATCH=$TS"
  say "step $s: $BU args '$PA'"
  PA="$PA" SBIN=$B RUNS=l3_s1x SFX=_i14loc_$s NGEN=1 PROMPT=$O/ctx440k.txt \
    XE="$T16 LLAMA_MTP_MERGE=1 LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_RBUDGET_CANDIDATES=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1 $ON $NEW $P12 $BU" \
    $Q/opt/split977.sh
  SL=$Q/results/server_pp977_s977_l3_s1x_i14loc_$s.log
  say "step $s: $(grep "_i14loc_$s prompt_n" $Q/results/pp977.txt | tail -1 | cut -c1-200) | t@401408: $(grep -m1 'n_tokens = 401408,' $SL | grep -o 't = *[0-9.]* s')"
  x=$(journalctl -k --since "-10 min" --no-pager 2>/dev/null | grep -c "NVRM: Xid")
  [ "${x:-0}" -gt 0 ] && { say "NVRM: Xid seen after $s, stopped"; exit 1; }
done
say "QUEUE DONE"
