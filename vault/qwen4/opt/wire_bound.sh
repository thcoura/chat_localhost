#!/usr/bin/env bash
# speed bound of a smaller all-reduce wire at 977K (3 lanes, split scoring): the lossy 12-bit wire carries 0.76 of
# the BF16 bytes (what a lossless block code would reach, see opt/wire_stats.py), the Q8 wire 0.52. The output of
# these runs differs (lossy): only the speed is of interest, to decide whether a lossless code is worth writing.
Q=$MODELS_DIR/qwen4
SBIN=${SBIN:-$Q/bin_wip_t35_ur} RUNS="l3_s1x" SFX=_q12 XE="GGML_CUDA_AR_Q8_BLOCK=64 GGML_CUDA_AR_Q_BITS=12" $Q/opt/split977.sh
SBIN=${SBIN:-$Q/bin_wip_t35_ur} RUNS="l3_s1x" SFX=_q8 XE="GGML_CUDA_AR_Q8_BLOCK=32" $Q/opt/split977.sh
SBIN=${SBIN:-$Q/bin_wip_t35_ur} RUNS="l3_s1x" SFX=_ref $Q/opt/split977.sh
echo "[$(date +%T)] WIRE BOUND DONE" >> $Q/results/pp977.txt
