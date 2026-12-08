#!/usr/bin/env bash
# what does the host do between the graphs of a generation step at 977K (tensor t12 settings, 3 lanes)? The GPU-side
# profile shows ~3 idle gaps per step with almost no CUDA API call inside. For WSEC s of generation: CPU time and
# context switches per thread, then the syscall summary of the main thread (perf trace -s). Runs on the light CPU.
Q=$MODELS_DIR/qwen4; D=$Q/results; B=${SBIN:-$Q/bin_wip_t35_ur}; N=genhost; O=$D/gen_host.txt
C="GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
S=$D/server_pp977_$N.log; rm -f $S; : > $O
(PNAME=$N PBIN=$B NPRED=${NPRED:-7000} NMAX=1 PARGS="-ub 512 --backend-sampling" XENV="$C $U LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2 ${XE:-}" $Q/opt/pp977.sh > $D/gen_host_run.out 2>&1; echo "GEN HOST RUN END" >> $D/perf_1m.txt) &
t0=$(date +%s)
until grep -q "n_tokens = *97[0-9][0-9][0-9][0-9]," $S 2>/dev/null; do
  [ $(( $(date +%s) - t0 )) -gt 400 ] && { echo "GEN HOST: prefill end not seen" >> $D/perf_1m.txt; exit 1; }
  sleep 1
done
sleep 4
P=$(pgrep -x llama-server | head -1); [ -z "$P" ] && { echo "GEN HOST: no server" >> $D/perf_1m.txt; exit 1; }
snap(){ for t in /proc/$P/task/*; do
    read -r _ _ _ _ _ _ _ _ _ _ _ _ _ ut st _ < <(sed 's/^[0-9]* ([^)]*) //' $t/stat | awk '{print "x x x x x x x x x x x x x", $12, $13, "x"}')
    echo "${t##*/} $(cat $t/comm | tr ' ' '_') $ut $st $(awk '/^voluntary/{v=$2} /^nonvoluntary/{n=$2} END{print v, n}' $t/status) $(awk '{print $39}' $t/stat)"
  done; }
snap > $D/gen_host_a.txt; ta=$(date +%s.%N); sleep ${WSEC:-6}; snap > $D/gen_host_b.txt; tb=$(date +%s.%N)
echo "== per thread over $(echo "$tb - $ta" | bc) s (main thread tid $P): tid comm cpu%(user) cpu%(sys) voluntary_switches/s involuntary/s last_cpu, GPU util $(nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader | tr '\n' ' ')" >> $O
join <(sort $D/gen_host_a.txt) <(sort $D/gen_host_b.txt) | awk -v dt=$(echo "$tb - $ta" | bc) '{u=($9-$3)/dt; s=($10-$4)/dt; v=($11-$5)/dt; n=($12-$6)/dt; if (u+s >= 0.5 || v > 20) printf "   %8s %-18s user %5.1f%% sys %5.1f%% vol %8.0f/s invol %7.0f/s cpu %s\n", $1, $2, u, s, v, n, $13}' | sort -k4 -nr >> $O
echo "== syscalls of the main thread, ${TSEC:-4} s (perf trace -s)" >> $O
sudo -n perf trace -s -t $P -o $D/gen_host_trace.txt -- sleep ${TSEC:-4} > $D/gen_host_trace.err 2>&1
sudo -n chown $(id -u):$(id -g) $D/gen_host_trace.txt 2>/dev/null
grep -E "^ +[a-z_0-9]+ +[0-9]+|syscall|calls" $D/gen_host_trace.txt | head -16 >> $O
echo "GEN HOST DONE $(wc -l < $O) lines" >> $D/perf_1m.txt
wait
