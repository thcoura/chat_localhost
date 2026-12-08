#!/usr/bin/env bash
# clean-CPU comparison (waits for load < 3 before each run): accepted arithmetic (meta without the graph optimization
# step), with the step, and the split scoring of the indexer with selection chunks of 128 and 256 tokens.
Q=$MODELS_DIR/qwen4; D=$Q/results; L=$D/perf_1m.txt
gate() { local t0=$(date +%s); until awk '{exit !($1 < 3)}' /proc/loadavg; do [ $(( $(date +%s) - t0 )) -gt ${GATE_MAX:-3600} ] && { echo "SPLIT PERF: load still $(cut -d' ' -f1 /proc/loadavg) after ${GATE_MAX:-3600} s, running anyway" >> $L; return; }; sleep 10; done; }
run() { # label, split, extra env
  gate
  echo "## split perf $1 (load $(cut -d' ' -f1 /proc/loadavg))" >> $L
  SPLITS="LLAMA_QSA_SPLIT_INDEXER=$2" XTRA="$3" $Q/opt/split_test.sh
}
run "A0 accepted arithmetic"            0 "GGML_META_GRAPH_OPTIMIZE=0"
run "B0 graph optimize"                 0 ""
run "B1 split scoring, chunk 128"       1 ""
run "B1 split scoring, chunk 256"       1 "LLAMA_QSA_SEL_CHUNK=256"
run "B0 graph optimize (repeat)"        0 ""
echo "SPLIT PERF DONE" >> $L
