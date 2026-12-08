#!/usr/bin/env bash
# PLE conv as shifted copies in F32 with the F16 taps cast (LLAMA_PLE_CONV_SHIFT=1, build t28): output check at
# context 400K, VRAM at 1M (2 and 3 lanes), then the 977K QA (25 questions) because the output changes.
Q=$MODELS_DIR/qwen4; D=$Q/results; L=$D/pp977.txt
for p in $(ps -eo pid,args | grep -E "bash .*opt/goal_mq2.sh|opt/pp977.sh|qwen4/perf_1m.sh" | grep -v grep | awk '{print $1}'); do kill $p; done
SP=$(pgrep -x llama-server); [ -n "$SP" ] && kill -INT $SP; for i in $(seq 1 40); do pgrep -x llama-server >/dev/null || break; sleep 1; done
echo "[$(date +%T)] GMQ2 stopped by the conv F16 test: $(cat $D/goal_soak.txt 2>/dev/null | cut -d: -f4-)" >> $L
rm -rf $Q/bin_wip_t28 $Q/bin_wip_t28_ur; cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t28
BASE=$Q/bin_wip_t28 $Q/opt/build_mmq_variant.sh ur -DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1 > $D/build_mmq_ur_t28.log 2>&1
grep -q "VARIANT ur BUILD DONE" $D/build_mmq_ur_t28.log || { echo "CONV F16 TEST: variant build failed" >> $D/perf_1m.txt; exit 1; }
B=$Q/bin_wip_t28_ur
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
S="GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64"
echo "--- PLE conv F32 shift with F16 taps (build t28 ur) $(date +%T), old-path md5 5438c7a8 / 71cd8bd5" >> $D/perf_1m.txt
for e in "LLAMA_PLE_CONV_SHIFT=0" "LLAMA_PLE_CONV_SHIFT=1"; do
  echo "# conv: $e, 2 lanes, -ub 512 ctx 400K load=$(cut -d' ' -f1 /proc/loadavg)" >> $D/perf_1m.txt
  CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U $S $e" XARGS="-ub 512" $Q/perf_1m.sh
done
PBIN=$B PNAME=t28_2lanes XENV="$S" $Q/opt/vram_probe.sh
PBIN=$B PNAME=t28_shift_2lanes XENV="$S LLAMA_PLE_CONV_SHIFT=1" $Q/opt/vram_probe.sh
PBIN=$B PNAME=t28_shift_3lanes XENV="$S LLAMA_PLE_CONV_SHIFT=1 LLAMA_SPLIT_LANES=3" $Q/opt/vram_probe.sh
echo "CONV F16 PROBES DONE" >> $D/perf_1m.txt
# QA 977K with the conv in F32 (2 lanes)
. <(sed -n '/^T5=(/p; /^F=(/p' $Q/opt/pp977.sh)
cd $Q; echo "--- QA 977K TENSOR t10 + PLE conv shift (-ub 512, 2 lanes) bin_wip_t28_ur $(date +%T)" >> results/qa_1m.txt
n0=$(wc -l < results/qa_1m.jsonl 2>/dev/null || echo 0)
env "${T5[@]}" GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200 $U $S LLAMA_PLE_CONV_SHIFT=1 QBIN=$B QARGS="-ub 512 --backend-sampling" ./qa_1m.sh > results/qa_t10conv.out 2>&1
tail -n +$((n0+1)) results/qa_1m.jsonl > results/qa_1m_t10conv.jsonl
SP=$(pgrep -x llama-server); [ -n "$SP" ] && kill -INT $SP; for i in $(seq 1 40); do pgrep -x llama-server >/dev/null || break; sleep 1; done
echo "QA t10conv: $(python3 opt/qa_keys.py results/qa_1m_t10conv.jsonl | cut -c1-300)" >> $D/perf_1m.txt
echo "CONV F16 TEST DONE" >> $D/perf_1m.txt
(GBIN=$Q/bin_wip_t27_ur MAXSOAK=40 nohup $Q/opt/goal_mq2.sh > $D/goal_mq2.out 2>&1 &)
