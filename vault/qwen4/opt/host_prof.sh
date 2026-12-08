#!/usr/bin/env bash
# host-side profile of the server's main thread during a 977K prefill (3 lanes): where the one thread that feeds the
# GPUs spends its CPU time. Everything of this script runs on the light CPU; the server's main thread on the heavy one.
Q=$MODELS_DIR/qwen4; D=$Q/results; LIGHT=${LIGHT:-15}; HEAVY=${HEAVY:-14}
taskset -cp $LIGHT $$ > /dev/null
(SBIN=${SBIN:-$Q/bin_wip_t32_ur} RUNS="${RUNS:-l3_b0}" $Q/opt/split977.sh > $D/split977.out 2>&1 &)
S=$D/server_pp977_s977_${RUNS:-l3_b0}.log
t0=$(date +%s); until grep -q "n_tokens = *3[0-9][0-9][0-9][0-9][0-9]," $S 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 240 ]; do sleep 2; done
P=$(pgrep -x llama-server | head -1); [ -z "$P" ] && { echo "HOST PROF: no server" >> $D/perf_1m.txt; exit 1; }
echo "HOST PROF start at $(grep 'progress =' $S | tail -1 | grep -o 'n_tokens = *[0-9]*') pid $P main on cpu $(awk '{print $39}' /proc/$P/task/$P/stat), cpu$HEAVY freq $(cat /sys/devices/system/cpu/cpu$HEAVY/cpufreq/scaling_cur_freq) kHz" >> $D/perf_1m.txt
(for i in $(seq 1 20); do cat /sys/devices/system/cpu/cpu$HEAVY/cpufreq/scaling_cur_freq; sleep 1; done > $D/host_prof_freq.txt) &
sudo -n perf record -F 1999 -g -t $P -o $D/host_prof.data -- sleep 20 > $D/host_prof_record.txt 2>&1
sudo -n perf report -i $D/host_prof.data --no-children --sort dso,symbol --stdio 2>/dev/null | grep -v "^#" | grep "%" | head -60 > $D/host_prof_report.txt
sudo -n perf report -i $D/host_prof.data --no-children --sort dso --stdio 2>/dev/null | grep -v "^#" | grep "%" | head -12 > $D/host_prof_dso.txt
sudo -n chown $(id -u):$(id -g) $D/host_prof.data 2>/dev/null
echo "HOST PROF DONE freq kHz min/avg/max $(sort -n $D/host_prof_freq.txt | awk '{a[NR]=$1; s+=$1} END {print a[1], int(s/NR), a[NR]}')" >> $D/perf_1m.txt
