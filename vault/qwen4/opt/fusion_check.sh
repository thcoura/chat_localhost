#!/usr/bin/env bash
# does the fused MoE reduction compute a weighted sum of the expert outputs? Dumps the expert outputs, the gated shared
# expert and the FFN output of every layer on each device (CUDA graphs off, one run per device: the inputs are the same)
# and checks on the host (opt/fusion_check.py), with the partial tensors of the two devices added, the identity
#   ffn_out = sum_s w_s * ffn_moe_down[:, s] + ffn_shexp_gated   (some weights w_s per token)
# Runs: A0 = meta backend without the graph optimization step (the behaviour of the accepted configuration), A1 = the same
# with the split scoring on (known to change the output: validates the check), B0 = with the graph optimization step.
Q=$MODELS_DIR/qwen4; D=$Q/results; P=$Q/prompts/dump
run() { # name, split, extra env
  for d in 0 1; do
    rm -f $P/fc_$1_dev$d.bin
    NMAX=0 SPLITS="LLAMA_QSA_SPLIT_INDEXER=$2" XTRA="GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DUMP_NAME=ffn_moe_down-,ffn_shexp_gated-,ffn_out- GGML_CUDA_DUMP_FILE=$P/fc_$1_dev$d.bin GGML_CUDA_DUMP_EVERY=${EVERY:-30} GGML_CUDA_DUMP_MAX=${MAXREC:-4} GGML_CUDA_DUMP_DEV=$d $3" $Q/opt/split_test.sh
  done
  echo "FUSION CHECK $1 dumped $(ls -la $P/fc_$1_dev0.bin $P/fc_$1_dev1.bin | awk '{print $5}' | tr '\n' ' ')bytes" >> $D/perf_1m.txt
  python3 $Q/opt/fusion_check.py $P/fc_$1_dev0.bin $P/fc_$1_dev1.bin > $D/fusion_check_$1.txt 2>&1
  echo "FUSION CHECK $1: $(tail -1 $D/fusion_check_$1.txt)" >> $D/perf_1m.txt
  rm -f $P/fc_$1_dev0.bin $P/fc_$1_dev1.bin
}
for r in ${RUNS:-A1 A0 B0}; do
  case $r in
    A0) run A0 0 "GGML_META_GRAPH_OPTIMIZE=0";;
    A1) run A1 1 "GGML_META_GRAPH_OPTIMIZE=0";;
    B0) run B0 0 "GGML_META_GRAPH_OPTIMIZE=1";;
    B1) run B1 1 "GGML_META_GRAPH_OPTIMIZE=1";;
  esac
done
echo "FUSION CHECK DONE" >> $D/perf_1m.txt
