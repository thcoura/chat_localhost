#!/usr/bin/env bash
# item 4: env-only A/B of LLAMA_GRAPH_CAPTURE_ON_CHANGE=4 (default 64) with change 1 (LLAMA_MTP_MERGE_MAX_SEQS=1), t45_ur
M=$MODELS_DIR/qwen4/opt/multislot; B=$MODELS_DIR/qwen4/bin_wip_t45_ur
export SERVE=$MODELS_DIR/qwen4/results/multislot/serve_tensor_capture.sh BENCH_ARGS="--n 1,4 --npredict 2000"
$M/ms_run.sh c4_base BIN=$B LLAMA_MTP_MERGE_MAX_SEQS=1 --
sleep 5
$M/ms_run.sh c4_cand BIN=$B LLAMA_MTP_MERGE_MAX_SEQS=1 CAPTURE_ON_CHANGE=4 --
echo "AB C4 DONE $(date +%T)"
