#!/usr/bin/env bash
# MoE column tile width: microbenchmark of the qwen4exp MoE shapes with GGML_CUDA_MMQ_ID_J_SCALE 100..400
Q=$MODELS_DIR/qwen4; O=$Q/results/moe_j_bench.txt; : > $O
until grep -qE "^EXIT" $Q/llama-p2p/build_j.log; do sleep 3; done
grep -q "EXIT 0" $Q/llama-p2p/build_j.log || { echo "BUILD FAILED" >> $O; exit 1; }
cd $Q/llama-p2p
for sc in 100 150 200 300 400; do
  echo "== J scale $sc" >> $O
  env GGML_CUDA_MMQ_ID_J_SCALE=$sc CUDA_VISIBLE_DEVICES=0 timeout 100 build/bin/test-backend-ops perf -b CUDA0 -p "n_mats=256" 2>&1 | grep "MUL_MAT_ID" | sed 's/\x1b\[[0-9;]*m//g' | sed 's/,m_v=.*):/):/' | cut -c1-150 >> $O
done
for sc in 100 200 400; do echo "== test J scale $sc: $(env GGML_CUDA_MMQ_ID_J_SCALE=$sc CUDA_VISIBLE_DEVICES=0 timeout 900 build/bin/test-backend-ops test -o MUL_MAT_ID -b CUDA0 2>&1 | grep -E 'tests passed|FAIL' | sort | uniq -c | tail -2 | tr '\n' ' ')" >> $O; done
echo "MOE J BENCH DONE" >> $O
