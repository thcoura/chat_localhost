#!/usr/bin/env bash
# is the accepted tensor configuration computing the fused MoE reduction correctly? Dumps ffn_out of every layer on
# device 0 (split scoring off, CUDA graphs off) in three configurations: A the meta backend without the graph
# optimization step (behaviour until now), B with it, C with every fusion disabled (reference arithmetic).
Q=$MODELS_DIR/qwen4; D=$Q/results; P=$Q/prompts/dump
run() { # name, extra env
  rm -f $P/fd_$1.bin
  NMAX=0 SPLITS="LLAMA_QSA_SPLIT_INDEXER=0" XTRA="GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DUMP_NAME=${DNAMES:-ffn_out-} GGML_CUDA_DUMP_FILE=$P/fd_$1.bin GGML_CUDA_DUMP_EVERY=${EVERY:-10} GGML_CUDA_DUMP_MAX=${MAXREC:-12} GGML_CUDA_DUMP_DEV=${DDEV:-0} $2" $Q/opt/split_test.sh
  echo "FUSION DUMP $1: $(tail -3 $D/perf_1m.txt | grep 'code_300k' | grep -o 'md5=[0-9a-f]*')" >> $D/perf_1m.txt
}
run A "GGML_META_GRAPH_OPTIMIZE=0"
run B "GGML_META_GRAPH_OPTIMIZE=1"
run C "GGML_CUDA_DISABLE_FUSION=1"
echo "FUSION DUMP DONE" >> $D/perf_1m.txt
