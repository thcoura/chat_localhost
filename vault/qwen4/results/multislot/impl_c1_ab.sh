#!/usr/bin/env bash
# change 1 A/B: t44_ur without and with LLAMA_MTP_MERGE_MAX_SEQS=1, fresh servers, same ms_bench sequence
M=$MODELS_DIR/qwen4/opt/multislot; B=$MODELS_DIR/qwen4/bin_wip_t44_ur
export BENCH_ARGS="--n 1,4 --npredict 2000"
$M/ms_run.sh c1_base BIN=$B --
sleep 5
$M/ms_run.sh c1_cand BIN=$B LLAMA_MTP_MERGE_MAX_SEQS=1 --
echo "AB C1 DONE $(date +%T)"
