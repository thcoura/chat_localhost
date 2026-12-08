#!/usr/bin/env bash
# (1) QA 977K of the exact BF16 wire through the non-blocking path; (2) indexer selection under lossy wires:
# sorted top-k picks of the decode steps after a 121K prefill, exact vs Q8+1 outlier vs Q12 (GGML_CUDA_TOPK_DUMP)
Q=$MODELS_DIR/qwen4
until grep -q "WIRE TESTS DONE" $Q/results/perf_1m.txt; do sleep 5; done
until ! pgrep -x llama-server >/dev/null; do sleep 2; done
B=$Q/bin_wip_q12
T="LLAMA_KPOOL_NEW_CHUNK=4096 NOOT=1 SM=tensor LLAMA_MTP_N_CTX=65536 LLAMA_MTP_KV_WINDOW=16384 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 LLAMA_SPLIT_OVERLAP=1 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 LLAMA_KV_PAD_GEOM=16 LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1"
echo "--- QA 977K TENSOR t5 (BF16 async wire) bin_wip_q12 $(date +%T)" >> $Q/results/qa_1m.txt
( cd $Q; env $T GGML_CUDA_AR_Q8_BLOCK=0 GGML_CUDA_AR_BF16_ASYNC=1 QBIN=$B QARGS="-ub 256 --backend-sampling" ./qa_1m.sh > $Q/results/qa_t5.out 2>&1 )
tail -25 $Q/results/qa_1m.jsonl > $Q/results/qa_1m_t5.jsonl
echo "QA T5 DONE" >> $Q/results/hyp_tests.log
until ! pgrep -x llama-server >/dev/null; do sleep 2; done
TC=$(echo "$T" | tr ' ' ',')
D=$Q/results
( cd $Q; TGC=100000000 TGARGS="-ub 256 --backend-sampling" BINS="dx=$B@$TC,GGML_CUDA_AR_Q8_BLOCK=0,GGML_CUDA_AR_BF16_ASYNC=1,GGML_CUDA_NO_GRAPH=1,GGML_CUDA_TOPK_DUMP=$D/topk_exact.txt dq8=$B@$TC,GGML_CUDA_AR_Q8_BLOCK=32,GGML_CUDA_AR_Q8_OUTLIERS=1,GGML_CUDA_NO_GRAPH=1,GGML_CUDA_TOPK_DUMP=$D/topk_q8.txt dq12=$B@$TC,GGML_CUDA_AR_Q8_BLOCK=64,GGML_CUDA_AR_Q_BITS=12,GGML_CUDA_NO_GRAPH=1,GGML_CUDA_TOPK_DUMP=$D/topk_q12.txt" ./tg_ab.sh > $Q/results/topk_dump.out 2>&1 )
echo "TOPK DUMP DONE" >> $Q/results/hyp_tests.log
