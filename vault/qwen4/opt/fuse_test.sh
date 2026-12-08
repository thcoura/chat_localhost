#!/usr/bin/env bash
# indexer + top-k fused in the CUDA backend (GGML_CUDA_LI_TOPK_FUSE=1): microbenchmark, operator tests of the refactored
# kernels, then the real prefill (md5 must not change, also with the slow rows forced every 7th row)
Q=$MODELS_DIR/qwen4; D=$Q/results; O=$D/fuse_test.txt; B=$Q/bin_wip_t21
until grep -q "${WAITFOR:-GEOM T9 DONE}" $D/perf_1m.txt; do sleep 5; done
until ! pgrep -x llama-server >/dev/null; do sleep 2; done
until grep -q "BUILD EXIT" $D/build_t21b.log; do sleep 3; done
[ -e $B ] || cp -a $Q/llama-p2p/build/bin $B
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
echo "FUSE MICRO DONE" >> $O
quiet() { for i in $(seq 1 240); do l=$(cut -d' ' -f1 /proc/loadavg); awk "BEGIN{exit !($l < 3.0)}" && return 0; sleep 5; done; return 1; }
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
echo "--- indexer + top-k fused, quiet CPU $(date +%T)" >> $D/perf_1m.txt
run() { quiet; echo "# fuse $1 load=$(cut -d' ' -f1 /proc/loadavg)" >> $D/perf_1m.txt; shift; "$@"; }
run "-ub 256 ctx 1M fuse 1 (ref md5 23b44d79 / 827f35bd)" env CFGS=tnsx PBIN=$B XENV="$X GGML_CUDA_LI_TOPK_FUSE=1" $Q/perf_1m.sh
run "-ub 256 ctx 1M fuse 1 slow rows every 7" env CFGS=tnsx PBIN=$B XENV="$X GGML_CUDA_LI_TOPK_FUSE=1 GGML_CUDA_TOP_K_SAMPLE_SLOW_EVERY=7" $Q/perf_1m.sh
run "-ub 256 ctx 1M fuse 0, new build" env CFGS=tnsx PBIN=$B XENV="$X" $Q/perf_1m.sh
run "-ub 512 ctx 400K fuse 1 (ref md5 5438c7a8 / 71cd8bd5)" env CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U GGML_CUDA_LI_TOPK_FUSE=1" XARGS="-ub 512" $Q/perf_1m.sh
run "-ub 512 ctx 400K fuse 0, new build" env CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U" XARGS="-ub 512" $Q/perf_1m.sh
echo "FUSE PERF DONE" >> $D/perf_1m.txt
