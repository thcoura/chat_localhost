#!/usr/bin/env bash
# debug: dump named nodes on device 0 (GGML_CUDA_DUMP_*, CUDA graphs off) with the split scoring off and on, to find
# the first node whose result differs. DNAMES (substrings), EVERY/MAXREC choose the records.
Q=$MODELS_DIR/qwen4; D=$Q/results; P=$Q/prompts/dump
for v in 0 1; do
  rm -f $P/dump_$v.bin
  NMAX=0 SPLITS="LLAMA_QSA_SPLIT_INDEXER=$v" XTRA="GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DUMP_NAME=${DNAMES:--23} GGML_CUDA_DUMP_FILE=$P/dump_$v.bin GGML_CUDA_DUMP_EVERY=${EVERY:-1} GGML_CUDA_DUMP_MAX=${MAXREC:-40} GGML_CUDA_DUMP_DEV=${DDEV:-0}" $Q/opt/split_test.sh
done
echo "SPLIT DUMP DONE $(ls -la $P | awk 'NR>1{print $5}' | tr '\n' ' ')" >> $D/perf_1m.txt
