#!/usr/bin/env bash
# host-side profile of the server's main thread during generation at 977K (tensor t12 settings, 3 lanes): where the
# time between two decode steps goes. Runs on the light CPU; perf attaches to the main thread once the prefill ends.
Q=$MODELS_DIR/qwen4; D=$Q/results; B=${SBIN:-$Q/bin_wip_t39_ur}; N=genprof
C="GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
S=$D/server_pp977_$N.log; rm -f $S $D/gen_prof.data
(PNAME=$N PBIN=$B NPRED=${NPRED:-6000} NMAX=1 PARGS="-ub 512 --backend-sampling" XENV="$C $U LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2 ${XE:-}" $Q/opt/pp977.sh > $D/gen_prof_run.out 2>&1; echo "GEN PROF RUN END" >> $D/perf_1m.txt) &
t0=$(date +%s)
until grep -q "n_tokens = *97[0-9][0-9][0-9][0-9]," $S 2>/dev/null; do
  [ $(( $(date +%s) - t0 )) -gt 400 ] && { echo "GEN PROF: prefill end not seen" >> $D/perf_1m.txt; exit 1; }
  sleep 1
done
sleep 4
P=$(pgrep -x llama-server | head -1); [ -z "$P" ] && { echo "GEN PROF: no server" >> $D/perf_1m.txt; exit 1; }
echo "GEN PROF start pid $P, GPU util $(nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader | tr '\n' ' ')" >> $D/perf_1m.txt
sudo -n perf record -F 3999 ${CG:--g} -t $P -o $D/gen_prof.data -- sleep ${PSEC:-12} > $D/gen_prof_record.txt 2>&1
sudo -n chown $(id -u):$(id -g) $D/gen_prof.data
echo "GEN PROF DONE $(tail -1 $D/gen_prof_record.txt | cut -c1-90)" >> $D/perf_1m.txt
