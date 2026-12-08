#!/usr/bin/env bash
# reproduce the failure of the 300K request with capture on change on t6 (-ub 256, ctx 1M) and keep the server log
Q=$MODELS_DIR/qwen4; D=$Q/results; B=$Q/bin_wip_t18
until grep -q "CAPTURE TEST DONE" $D/perf_1m.txt; do sleep 3; done
until ! pgrep -x llama-server >/dev/null; do sleep 2; done
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64"
echo "# t6 -ub 256 ctx 1M + capture, repeat" >> $D/perf_1m.txt; CFGS=tnsx PBIN=$B XENV="$X" $Q/perf_1m.sh
cp $D/server_perf_tnsx.log $D/server_capture_t6_a.log
echo "# t6 -ub 256 ctx 1M + capture + evict 1s" >> $D/perf_1m.txt; CFGS=tnsx PBIN=$B XENV="$X GGML_CUDA_GRAPH_EVICT_MS=1000" $Q/perf_1m.sh
cp $D/server_perf_tnsx.log $D/server_capture_t6_b.log
echo "CAPTURE T6 REPRO DONE" >> $D/perf_1m.txt
