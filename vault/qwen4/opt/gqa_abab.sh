#!/usr/bin/env bash
# base vs GGML_CUDA_FATTN_GQA_NCOLS2=2 alternated (A B A B) so both arms see similar CPU contention
Q=$MODELS_DIR/qwen4; export PBIN=$Q/bin_wip_fus5 CFGS=tnsx
echo "--- TENSOR exact: base/GQA2 alternado ABAB $(date +%T)" >> $Q/results/perf_1m.txt
for r in 1 2; do
  echo "# base r$r load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt; XENV= $Q/perf_1m.sh
  echo "# gqa2 r$r load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt; XENV=GGML_CUDA_FATTN_GQA_NCOLS2=2 $Q/perf_1m.sh
done
echo "GQA ABAB DONE" >> $Q/results/perf_1m.txt
