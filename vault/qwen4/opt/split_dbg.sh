#!/usr/bin/env bash
# debug: hashes of the selection and of the layer outputs with the split scoring off and on (no MTP, 121K prompt only)
Q=$MODELS_DIR/qwen4; D=$Q/results
cd $Q/llama-p2p && nice -n 10 cmake --build build --target llama-server -j 6 > build_split6.log 2>&1; cd $Q
grep -q "Built target llama-server" llama-p2p/build_split6.log || { echo "SPLIT DBG: build failed" >> $D/perf_1m.txt; exit 1; }
for v in 0 1; do
  NMAX=0 SPLITS="LLAMA_QSA_SPLIT_INDEXER=$v" XTRA="LLAMA_DEBUG_SUM=1 LLAMA_DEBUG_SUM_FROM=${DFROM:-0} LLAMA_DEBUG_SUM_N=${DN:-200000}" $Q/opt/split_test.sh
  grep "^DBGSUM" $D/server_split_$v.log > $D/dbgsum_$v.txt
done
echo "SPLIT DBG DONE lines $(wc -l < $D/dbgsum_0.txt) $(wc -l < $D/dbgsum_1.txt)" >> $D/perf_1m.txt
