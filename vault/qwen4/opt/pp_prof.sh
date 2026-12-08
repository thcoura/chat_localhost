#!/usr/bin/env bash
# GPU-side profile (nsys, 3 s window at 900K tokens) of the 977K prefill with the current tensor settings
# (3 lanes, split scoring of the indexer with one exchange per layer). Runs on the light CPU.
Q=$MODELS_DIR/qwen4; D=$Q/results; B=${SBIN:-$Q/bin_wip_t40_ur}; N=${PNAME:-tpp977_t12}
C="GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
. <(sed -n '/^T5=(/p; /^F=(/p' $Q/opt/pp977.sh)
rm -f $Q/nsys/${N}_w*.nsys-rep $Q/nsys/${N}_w*.sqlite
env "${F[@]}" "${T5[@]}" $C $U LLAMA_SPLIT_LANES=${LANES:-3} LLAMA_QSA_SPLIT_INDEXER=2 ${XE:-} GTRACE=${GTRACE:-node} WIN1=${WIN1:-900000} WIN2=99999999 WSEC=3 PBIN=$B PNAME=$N PARGS="-ub 512 --backend-sampling" $Q/nsys/nsys_pp977_win.sh > $D/pp_prof_run.out 2>&1
W=${WIN1:-900000}
[ -f $Q/nsys/${N}_w$W.sqlite ] && python3 $Q/nsys/pp_analyze.py $Q/nsys/${N}_w$W.sqlite 22 > $D/pp_prof_$N.txt 2>&1
echo "PP PROF DONE $N $(ls -la $Q/nsys/${N}_w$W.sqlite 2>/dev/null | awk '{print $5}') bytes; server left: $(pgrep -x llama-server | wc -l)" >> $D/perf_1m.txt
