#!/usr/bin/env bash
# Goal queue 3 (tensor t10 = bin_wip_t27_ur with the shared cuBLAS handle and the MTP ubatch of 64): clean measurements
# quiet CPU (1-minute load below 3). While the CPU is busy the GPUs run soak repetitions of the same config at 977K
# with GPU core dumps, which count for the fault statistics of the variant. Usage: [MAXSOAK=60] opt/goal_mq.sh
Q=$MODELS_DIR/qwen4; D=$Q/results; L=$D/pp977.txt; B=${GBIN:-$Q/bin_wip_t21_ur}
C="GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 $C"
CD="CUDA_ENABLE_USER_TRIGGERED_COREDUMP=1 CUDA_COREDUMP_PIPE=$Q/prompts/gpucore/corepipe_%p CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1 CUDA_COREDUMP_GENERATION_FLAGS=skip_global_memory,skip_shared_memory,skip_local_memory,skip_constbank_memory CUDA_COREDUMP_SHOW_PROGRESS=1 CUDA_COREDUMP_FILE=$Q/prompts/gpucore/gpucore_%p_%t"
# hang: write any byte to prompts/gpucore/corepipe_<pid> to dump the GPU state of a stalled server (not verified yet: check the pipe exists at the first launch)
load() { cut -d' ' -f1 /proc/loadavg; }
busy() { awk "BEGIN{exit !($(load) >= 3.0)}"; }
nsoak=0; nfail=0
fault_line() { # fault_line <run name>
  local S=$D/server_pp977_$1.log
  echo "tokens $(grep 'progress =' $S | tail -1 | sed 's/.*n_tokens = *\([0-9]*\).*/\1/') | $(grep -E 'Device:|SM:|Warp:|Error PC' $S | sed 's/.*coredump: *- //' | tr '\n' ' ' | cut -c1-130) | $(grep -iE 'CUDA error:|in function' $S | tail -2 | sed 's/.*E //' | tr '\n' ' ' | cut -c1-160) | $(journalctl -k --since '-5 min' --no-pager 2>/dev/null | grep -i 'xid' | grep -o 'PCI:[0-9a-f:]*' | head -1) $(journalctl -k --since '-5 min' --no-pager 2>/dev/null | grep -i 'xid' | grep -o 'GPC[ 0-9A-Za-z_,]*' | head -1)"
}
soak() {
  [ $(df --output=avail -BG /home | tail -1 | tr -dc 0-9) -lt 150 ] && { echo "[$(date +%T)] GMQ soak skipped: disk below 150G" >> $L; sleep 60; return; }
  nsoak=$((nsoak+1)); local n=gs3_t10_$nsoak
  PNAME=$n PBIN=$B NPRED=64 PARGS="-ub 512 --backend-sampling" XENV="$C $U $CD" $Q/opt/pp977.sh
  if tail -3 $L | grep -q "$n FAILED\|$n LOAD FAILED"; then nfail=$((nfail+1)); sleep 2; echo "[$(date +%T)] GMQ FAULT in soak $n (load $(load)): $(fault_line $n)" >> $L; fi
  echo "$(date +%T) ur soak under busy CPU: $nfail faults in $nsoak runs" > $D/goal_soak.txt
}
gate() { while busy && [ $nsoak -lt ${MAXSOAK:-60} ]; do soak; done; for i in $(seq 1 720); do busy || break; sleep 5; done; }
run() { # run <name> <pargs> <extra env> [NMAX]: one 977K measurement with 512 generated tokens
  gate; echo "[$(date +%T)] GMQ $1 start load $(load)" >> $L
  PNAME=$1 PBIN=$B NPRED=512 NMAX=${4:-1} PARGS="$2" XENV="$C $U $CD $3" $Q/opt/pp977.sh
  tail -3 $L | grep -q "$1 FAILED\|$1 LOAD FAILED" && { sleep 2; echo "[$(date +%T)] GMQ $1 failed: $(fault_line $1)" >> $L; }
}
until ! pgrep -x llama-server >/dev/null; do sleep 3; done
echo "[$(date +%T)] GMQ3 start, up $(uptime -p)" >> $L
run c_l2_a          "-ub 512 --backend-sampling" ""
run c_l3_a          "-ub 512 --backend-sampling" "LLAMA_SPLIT_LANES=3"
run c_l2_b          "-ub 512 --backend-sampling" ""
run c_l3_b          "-ub 512 --backend-sampling" "LLAMA_SPLIT_LANES=3"
run c_l2_noflat     "-ub 512 --backend-sampling" "GGML_CUDA_IM2COL_FLAT=0"
run c_l2_b4096      "-ub 512 -b 4096 --backend-sampling" ""
run c_l2_b8192      "-ub 512 -b 8192 --backend-sampling" ""
run c_l2_kp8192     "-ub 512 --backend-sampling" "LLAMA_KPOOL_NEW_CHUNK=8192"
for n in 2 3 4; do gate; echo "# clean lanes $n -ub 512 ctx 400K load=$(load)" >> $D/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U LLAMA_SPLIT_LANES=$n" XARGS="-ub 512" $Q/perf_1m.sh; done
gate; echo "# ubatch trace -ub 512 ctx 400K, 3 lanes load=$(load)" >> $D/perf_1m.txt
CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U LLAMA_SPLIT_LANES=3 LLAMA_UBATCH_TRACE=1" XARGS="-ub 512" $Q/perf_1m.sh; cp $D/server_perf_tnsx.log $D/server_ubt_t10.log 2>/dev/null
echo "[$(date +%T)] GMQ3 STEPS DONE" >> $L
while [ $nsoak -lt ${MAXSOAK:-60} ]; do soak; done
echo "[$(date +%T)] GMQ END: $nfail faults in $nsoak soak runs of the ur variant" >> $L
