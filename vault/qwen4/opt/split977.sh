#!/usr/bin/env bash
# 977K, -ub 512, 512 generated tokens, build t31 (bin_wip_t31_ur), CPU load < 3 before each run:
# CPUs: run under `taskset -c 15` (client, monitors); the server takes 14,15 and opt/pin_server.sh separates its threads.
#   b0     graph optimization step on, split scoring off (the new reference arithmetic), 2 lanes
#   s128   split scoring, selection chunks of 128 tokens
#   s256   split scoring, selection chunks of 256 tokens
#   NGEN: tokens to generate (default 512). NMX: MTP draft tokens (default 1, 0 = no MTP context). PA: server arguments. XE: extra environment. SFX: suffix of the run names. g_ref / g_nowait: generation with and without the host wait of the kernel all-reduce.
#   b0 again, then the same three with 3 lanes; s1x / l3_s1x: split scoring with one exchange per layer (SBIN: binary)
Q=$MODELS_DIR/qwen4; D=$Q/results; L=$D/pp977.txt; B=${SBIN:-$Q/bin_wip_t31_ur}
C="GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
CD="CUDA_ENABLE_USER_TRIGGERED_COREDUMP=1 CUDA_COREDUMP_PIPE=$Q/prompts/gpucore/corepipe_%p CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1 CUDA_COREDUMP_GENERATION_FLAGS=skip_global_memory,skip_shared_memory,skip_local_memory,skip_constbank_memory CUDA_COREDUMP_FILE=$Q/prompts/gpucore/gpucore_%p_%t"
# the heavy CPU must be free: its busy share over 2 s below 20 % (the load average of the machine says nothing now,
# the other CPUs belong to other work)
busy14() { local a b; a=($(grep "^cpu${HEAVY:-14} " /proc/stat)); sleep 2; b=($(grep "^cpu${HEAVY:-14} " /proc/stat)); local t=0 i=0; for k in 1 2 3 4 5 6 7 8; do t=$((t + b[k] - a[k])); done; i=$((b[4] - a[4] + b[5] - a[5])); [ $t -gt 0 ] && [ $(( (t - i)*100/t )) -ge 20 ]; }
gate() { local t0=$(date +%s); while busy14; do [ $(( $(date +%s) - t0 )) -gt ${GATE_MAX:-600} ] && { echo "[$(date +%T)] S977 CPU ${HEAVY:-14} still busy, running anyway" >> $L; return; }; sleep 5; done; }
run() { # name, extra env
  gate; echo "[$(date +%T)] S977 $1 start load $(cut -d' ' -f1 /proc/loadavg)" >> $L
  PNAME=$1${SFX:-} PBIN=$B NPRED=${NGEN:-512} NMAX=${NMX:-1} PARGS="${PA:--ub 512 --backend-sampling}" XENV="$C $U $CD $2 ${XE:-}" $Q/opt/pp977.sh
}
for r in ${RUNS:-b0 s128 s256 b0b l3_b0 l3_s128 l3_s256}; do
  case $r in
    b0)      run s977_b0      "";;
    s128)    run s977_s128    "LLAMA_QSA_SPLIT_INDEXER=1";;
    s256)    run s977_s256    "LLAMA_QSA_SPLIT_INDEXER=1 LLAMA_QSA_SEL_CHUNK=256";;
    b0b)     run s977_b0b     "";;
    l3_b0)   run s977_l3_b0   "LLAMA_SPLIT_LANES=3";;
    l3_s128) run s977_l3_s128 "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=1";;
    l3_s256) run s977_l3_s256 "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=1 LLAMA_QSA_SEL_CHUNK=256";;
    s1x)     run s977_s1x     "LLAMA_QSA_SPLIT_INDEXER=2";;
    c256)    run s977_c256    "LLAMA_QSA_SEL_CHUNK=256";;
    s1x256)  run s977_s1x256  "LLAMA_QSA_SPLIT_INDEXER=2 LLAMA_QSA_SEL_CHUNK=256";;
    l3_s1x)  run s977_l3_s1x  "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2";;
    l3_s1x192) run s977_l3_s1x192 "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2 LLAMA_QSA_SEL_CHUNK=192";;
    l3_s1x256) run s977_l3_s1x256 "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2 LLAMA_QSA_SEL_CHUNK=256";;
    l2_s1x)    run s977_l2_s1x    "LLAMA_QSA_SPLIT_INDEXER=2";;
    l3_r11_20) run s977_l3_r11_20 "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2 LLAMA_QSA_SPLIT_RATIO=11/20";;
    l3_r3_5)   run s977_l3_r3_5   "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2 LLAMA_QSA_SPLIT_RATIO=3/5";;
    l3_r13_20) run s977_l3_r13_20 "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2 LLAMA_QSA_SPLIT_RATIO=13/20";;
    l3_r9_20)  run s977_l3_r9_20  "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2 LLAMA_QSA_SPLIT_RATIO=9/20";;
    l3_r7_10)  run s977_l3_r7_10  "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2 LLAMA_QSA_SPLIT_RATIO=7/10";;
    l3_r2_5)   run s977_l3_r2_5   "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2 LLAMA_QSA_SPLIT_RATIO=2/5";;
    g_ref)     run s977_g_ref     "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2";;
    g_ref2)    run s977_g_ref2    "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2";;
    g_ref3)    run s977_g_ref3    "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2";;
    g_nowait)  run s977_g_nowait  "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2 GGML_CUDA_AR_KERNEL_NO_WAIT=1";;
    g_nowait2) run s977_g_nowait2 "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2 GGML_CUDA_AR_KERNEL_NO_WAIT=1";;
    l3_r4_5)   run s977_l3_r4_5   "LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2 LLAMA_QSA_SPLIT_RATIO=4/5";;
  esac
done
echo "[$(date +%T)] S977 DONE" >> $L
