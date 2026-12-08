#!/usr/bin/env bash
# One GPU queue: measurement steps run only with a quiet CPU (1-minute load below 3); while the CPU is busy the GPU
# runs soak repetitions of the tensor -ub 512 config at 977K with GPU core dumps (the two faults so far came with a
# loaded CPU). Every fault is logged with its SM, kernel and Xid line. Usage: [MAXSOAK=40] opt/master_q.sh
Q=$MODELS_DIR/qwen4; D=$Q/results; L=$D/pp977.txt; B20=$Q/bin_wip_t20; B21=$Q/bin_wip_t21; O=$D/fuse_test.txt
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
CD="CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1 CUDA_COREDUMP_GENERATION_FLAGS=skip_global_memory,skip_shared_memory,skip_local_memory,skip_constbank_memory CUDA_COREDUMP_SHOW_PROGRESS=1 CUDA_COREDUMP_FILE=$Q/prompts/gpucore/gpucore_%p_%t"
load() { cut -d' ' -f1 /proc/loadavg; }
busy() { awk "BEGIN{exit !($(load) >= 3.0)}"; }
nsoak=0; nfail=0
soak() {
  nsoak=$((nsoak+1)); local n=mq_soak_$nsoak
  [ $(df --output=avail -BG /home | tail -1 | tr -dc 0-9) -lt 150 ] && { echo "[$(date +%T)] MQ soak skipped: disk below 150G" >> $L; sleep 60; return; }
  echo "[$(date +%T)] MQ $n start load $(cut -d' ' -f1-3 /proc/loadavg)" >> $L
  PNAME=$n PBIN=${SOAKBIN:-$B20} NPRED=64 PARGS="-ub 512 --backend-sampling" XENV="GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200 $U $CD $SOAKENV" $Q/opt/pp977.sh
  if tail -3 $L | grep -q "$n FAILED\|$n LOAD FAILED"; then
    nfail=$((nfail+1)); sleep 2; S=$D/server_pp977_$n.log
    echo "[$(date +%T)] MQ FAULT $nfail in $nsoak soak runs ($n, load $(cut -d' ' -f1-3 /proc/loadavg)): tokens $(grep 'progress =' $S | tail -1 | sed 's/.*n_tokens = *\([0-9]*\).*/\1/') | $(grep -E 'Device:|SM:|Warp:|Error PC' $S | sed 's/.*coredump: *- //' | tr '\n' ' ' | cut -c1-120) | $(journalctl -k --since '-5 min' --no-pager 2>/dev/null | grep -i 'xid' | grep -o 'GPC[ 0-9A-Za-z_,]*' | head -1) | dump $(ls -t $Q/prompts/gpucore/ | head -1) $(du -sh $Q/prompts/gpucore | cut -f1) total" >> $L
  fi
}
step() { # step <label> <command...>: soak while the CPU is busy, then run the command
  local label=$1; shift
  while busy && [ $nsoak -lt ${MAXSOAK:-40} ]; do soak; done
  for i in $(seq 1 360); do busy || break; sleep 5; done
  echo "# $label load=$(load)" >> $D/perf_1m.txt
  "$@"
}
micro() {
  [ -e $B21 ] || cp -a $Q/llama-p2p/build/bin $B21
  : > $O; cd $Q/llama-p2p
  for f in 0 1; do
    echo "== perf, fuse $f" >> $O
    env GGML_CUDA_TOP_K_SAMPLE=1 GGML_CUDA_LI_TOPK_FUSE=$f CUDA_VISIBLE_DEVICES=0 timeout 200 build/bin/test-backend-ops perf -b CUDA0 -o "LIGHTNING_INDEXER_TOP_K,LIGHTNING_INDEXER,TOP_K" -p "kv=245760|245760,256" 2>&1 | grep -E "us/run" | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-170 >> $O
  done
  echo "== perf, fuse 1, slow rows every 7" >> $O
  env GGML_CUDA_TOP_K_SAMPLE=1 GGML_CUDA_LI_TOPK_FUSE=1 GGML_CUDA_TOP_K_SAMPLE_SLOW_EVERY=7 CUDA_VISIBLE_DEVICES=0 timeout 200 build/bin/test-backend-ops perf -b CUDA0 -o "LIGHTNING_INDEXER_TOP_K" 2>&1 | grep -E "us/run" | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-170 >> $O
  for op in LIGHTNING_INDEXER LIGHTNING_INDEXER_IDX TOP_K; do
    echo "== test $op: $(env GGML_CUDA_TOP_K_SAMPLE=1 CUDA_VISIBLE_DEVICES=0 timeout 900 build/bin/test-backend-ops test -o $op -b CUDA0 2>&1 | grep -E 'tests passed|FAIL' | sort | uniq -c | tail -3 | tr '\n' ' ' | cut -c1-200)" >> $O
  done
  echo "FUSE MICRO DONE" >> $O; cd $Q
}
echo "[$(date +%T)] MQ start, up $(uptime -p)" >> $L
echo "--- master queue $(date +%T): fused indexer + top-k, then KV padding step" >> $D/perf_1m.txt
step "fuse micro" micro
step "fuse 1 -ub 256 ctx 1M (ref md5 23b44d79 / 827f35bd)" env CFGS=tnsx PBIN=$B21 XENV="$X GGML_CUDA_LI_TOPK_FUSE=1" $Q/perf_1m.sh
step "fuse 1 -ub 256 ctx 1M, slow rows every 7" env CFGS=tnsx PBIN=$B21 XENV="$X GGML_CUDA_LI_TOPK_FUSE=1 GGML_CUDA_TOP_K_SAMPLE_SLOW_EVERY=7" $Q/perf_1m.sh
step "fuse 0 -ub 256 ctx 1M, new build" env CFGS=tnsx PBIN=$B21 XENV="$X" $Q/perf_1m.sh
step "fuse 1 -ub 512 ctx 400K (ref md5 5438c7a8 / 71cd8bd5)" env CTX=400000 CFGS=tnsx PBIN=$B21 XENV="$X $U GGML_CUDA_LI_TOPK_FUSE=1" XARGS="-ub 512" $Q/perf_1m.sh
step "fuse 0 -ub 512 ctx 400K, new build" env CTX=400000 CFGS=tnsx PBIN=$B21 XENV="$X $U" XARGS="-ub 512" $Q/perf_1m.sh
echo "FUSE PERF DONE" >> $D/perf_1m.txt
for g in 16 4 16 4; do step "geom -ub 256 ctx 1M step $g" env CFGS=tnsx PBIN=$B20 XENV="$X LLAMA_KV_PAD_GEOM=$g" $Q/perf_1m.sh; done
for g in 16 4; do step "geom -ub 512 ctx 400K step $g" env CTX=400000 CFGS=tnsx PBIN=$B20 XENV="$X $U LLAMA_KV_PAD_GEOM=$g" XARGS="-ub 512" $Q/perf_1m.sh; done
echo "GEOM T9 DONE" >> $D/perf_1m.txt
while [ $nsoak -lt ${MAXSOAK:-40} ]; do soak; done
echo "[$(date +%T)] MQ END: $nfail faults in $nsoak soak runs" >> $L
