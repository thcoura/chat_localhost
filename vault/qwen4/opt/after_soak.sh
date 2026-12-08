#!/usr/bin/env bash
# after the -ub 512 soak: (1) ncu on the MoE matmul microbenchmark (is it bound by VRAM reads?), (2) KV padding step
# 16 against 4 on tensor t9 (is the gain still there after capture-on-change?)
Q=$MODELS_DIR/qwen4; D=$Q/results; B=$Q/bin_wip_t20; N=$D/ncu_moe.txt
until grep -q "SOAK ${WTAG:-soak512} END" $D/pp977.txt; do sleep 5; done
until ! pgrep -x llama-server >/dev/null; do sleep 2; done
: > $N
cd $Q/llama-p2p
for ty in iq3_s q4_K iq4_xs; do
  echo "== $ty  (J scale 200)" >> $N
  sudo -n env GGML_CUDA_MMQ_ID_J_SCALE=200 CUDA_VISIBLE_DEVICES=0 timeout 300 /usr/local/cuda-13.5/bin/ncu --kernel-name regex:mul_mat_q --launch-skip 200 --launch-count 3 \
      --section SpeedOfLight --section MemoryWorkloadAnalysis build/bin/test-backend-ops perf -b CUDA0 -p "type_a=$ty,.*n_mats=256.*m=512,n=512,k=2048" 2>&1 \
    | grep -E "mul_mat_q|Duration|Throughput|Mem Busy|Max Bandwidth|Pipe|Active|Error|error|No kernels" | sed 's/  */ /g' | cut -c1-170 >> $N
done
echo "NCU MOE DONE" >> $N
quiet() { for i in $(seq 1 240); do l=$(cut -d' ' -f1 /proc/loadavg); awk "BEGIN{exit !($l < 3.0)}" && return 0; sleep 5; done; return 1; }
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
echo "--- KV padding step on t9, quiet CPU $(date +%T)" >> $D/perf_1m.txt
for g in 16 4 16 4; do
  quiet; echo "# geom -ub 256 ctx 1M step $g load=$(cut -d' ' -f1 /proc/loadavg)" >> $D/perf_1m.txt; CFGS=tnsx PBIN=$B XENV="$X LLAMA_KV_PAD_GEOM=$g" $Q/perf_1m.sh
done
for g in 16 4; do
  quiet; echo "# geom -ub 512 ctx 400K step $g load=$(cut -d' ' -f1 /proc/loadavg)" >> $D/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U LLAMA_KV_PAD_GEOM=$g" XARGS="-ub 512" $Q/perf_1m.sh
done
echo "GEOM T9 DONE" >> $D/perf_1m.txt
