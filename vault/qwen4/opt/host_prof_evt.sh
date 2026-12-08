#!/usr/bin/env bash
# host-side profile (perf, LBR call stacks) of the server's main thread in the part of the 977K prefill where the
# cache sizes change most often (64K-128K: one change every 4096 tokens): what the remaining ~0.05 s per change is
# made of. Tensor t14 settings. Runs on the light CPU; the main thread stays on the heavy one.
Q=$MODELS_DIR/qwen4; D=$Q/results; B=${SBIN:-$Q/bin_wip_t38_ur}
(SBIN=$B RUNS="l3_s1x" SFX=_hprof XE="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=${ADOPT:-50}" $Q/opt/split977.sh > $D/host_prof_evt_run.out 2>&1; echo "HOST PROF EVT RUN END" >> $D/perf_1m.txt) &
S=$D/server_pp977_s977_l3_s1x_hprof.log; rm -f $S
t0=$(date +%s); until grep -q "n_tokens = *6[6-9][0-9][0-9][0-9]," $S 2>/dev/null; do
  [ $(( $(date +%s) - t0 )) -gt 120 ] && { echo "HOST PROF EVT: start position not seen" >> $D/perf_1m.txt; exit 1; }
  sleep 0.5
done
P=$(pgrep -x llama-server | head -1); [ -z "$P" ] && { echo "HOST PROF EVT: no server" >> $D/perf_1m.txt; exit 1; }
echo "HOST PROF EVT start at $(grep 'progress =' $S | tail -1 | grep -o 'n_tokens = *[0-9]*') pid $P" >> $D/perf_1m.txt
sudo -n perf record -F 4999 --call-graph lbr -t $P -o $D/host_prof_evt.data -- sleep ${PSEC:-7} > $D/host_prof_evt_record.txt 2>&1
sudo -n chown $(id -u):$(id -g) $D/host_prof_evt.data 2>/dev/null
echo "HOST PROF EVT DONE at $(grep 'progress =' $S | tail -1 | grep -o 'n_tokens = *[0-9]*') $(tail -1 $D/host_prof_evt_record.txt | cut -c1-80)" >> $D/perf_1m.txt
wait
