#!/usr/bin/env bash
# build the fork and make the binary directories of a test build: bin_wip_<T> (plain) and bin_wip_<T>_ur (the MMQ
# variant used in every measurement). Usage: opt/build_t.sh t37. No GPU work may run meanwhile (CPUs 14 and 15).
Q=$MODELS_DIR/qwen4; D=$Q/results; T=$1; LOG=$D/build_$T.log
pgrep -x llama-server >/dev/null && { echo "BUILD $T: a server is running, not started" > $LOG; exit 1; }
cd $Q/llama-p2p && cmake --build build --target llama-server test-backend-ops -j 2 > $LOG 2>&1 || { echo "BUILD $T FAILED (cmake)" >> $LOG; exit 1; }
rm -rf $Q/bin_wip_$T $Q/bin_wip_${T}_ur; cp -a $Q/llama-p2p/build/bin $Q/bin_wip_$T
BASE=$Q/bin_wip_$T $Q/opt/build_mmq_variant.sh ur -DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1 >> $LOG 2>&1
grep -q "VARIANT ur BUILD DONE" $LOG && echo "BUILD $T DONE $(date +%T)" >> $LOG || echo "BUILD $T FAILED (variant)" >> $LOG
