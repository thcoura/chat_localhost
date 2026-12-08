#!/usr/bin/env bash
# Profile the server main thread (perf record -g, as opt/gen_prof.sh) while N long generations run.
# usage: ms_prof.sh LABEL N SECONDS      (server already running on 8081; output results/multislot/prof_LABEL_N.txt)
set -u
Q=$MODELS_DIR/qwen4; D=$Q/results/multislot
[ $# -eq 3 ] || { echo "usage: $0 LABEL N SECONDS"; exit 2; }
LABEL=$1; N=$2; SEC=$3
say() { echo "[$(date +%T)] $*"; }
mkdir -p $D
PIDS=$(pgrep -x llama-server)
[ "$(echo "$PIDS" | wc -w)" = 1 ] || { say "REFUSED: need exactly one llama-server process, found: $PIDS"; exit 1; }
P=$PIDS
[ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' http://127.0.0.1:8081/health)" = 200 ] || { say "REFUSED: /health on 8081 is not 200"; exit 1; }
OUT=$D/prof_${LABEL}_$N.txt; DATA=$D/prof_${LABEL}_$N.data; MK=$D/prof_${LABEL}_$N.marker; BJ=$D/prof_bench_${LABEL}_$N.jsonl
rm -f $MK $DATA
# tokens for the prefill wait (10 s) + SEC + a few seconds at the measured per-request rate (N=1 ~265 tok/s, N=4
# ~165 tok/s), so that the requests end by themselves soon after the record and report draft_n / acceptance.
# (a client disconnect is not used to stop them: not verified that the server cancels a non-streamed request)
if [ "$N" = 1 ]; then RATE=280; else RATE=180; fi
NPRED=${NPRED:-$(( (SEC + 16) * RATE ))}
ndec() { curl -s -m 3 http://127.0.0.1:8081/slots | python3 -c "import json,sys; print(sum(s['next_token'][0]['n_decoded'] for s in json.load(sys.stdin) if s.get('is_processing')))"; }
taskset -c 16-31 python3 -u $Q/opt/multislot/ms_bench.py $BJ --port 8081 --n $N --npredict $NPRED --temp 0 --no-solo \
  --server-pid $P --label prof_$LABEL --marker $MK > $D/prof_bench_${LABEL}_$N.out 2>&1 &
BPID=$!
sleep 2
kill -0 $BPID 2>/dev/null || { say "FAILED: bench exited at once"; cat $D/prof_bench_${LABEL}_$N.out; exit 1; }
t0=$(date +%s)
until [ -f $MK ]; do
  kill -0 $BPID 2>/dev/null || { say "FAILED: bench died before release"; tail -5 $D/prof_bench_${LABEL}_$N.out; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 120 ] && { say "FAILED: marker not written in 120 s"; kill $BPID; exit 1; }
  sleep 1
done
say "bench pid $BPID released N=$N requests; waiting 10 s for prefill to end"
sleep 10
U=$(nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader | tr '\n' ';')
say "pre-record GPU: $U ; server main thread: $(ps -L -o tid,stat,pcpu,psr -p $P | awk -v p=$P '$1==p')"
kill -0 $BPID 2>/dev/null || { say "FAILED: bench ended before the record (check $D/prof_bench_${LABEL}_$N.out)"; exit 1; }
tk() { awk '{s=substr($0, index($0,")")+2); split(s,a," "); print a[12]+a[13]}' /proc/$P/task/$P/stat; }
d0=$(ndec); c0=$(tk); w0=$(date +%s.%N)
timeout $(( SEC + 30 )) sudo -n perf record -F 3999 ${CG:--g} -t $P -o $DATA -- sleep $SEC > $D/prof_${LABEL}_${N}_record.txt 2>&1
rc=$?
c1=$(tk); w1=$(date +%s.%N); d1=$(ndec)
say "perf record exit=$rc: $(tail -1 $D/prof_${LABEL}_${N}_record.txt | cut -c1-100)"
sudo -n chown $(id -u):$(id -g) $DATA 2>/dev/null
[ -s $DATA ] || { say "FAILED: no perf data"; kill $BPID 2>/dev/null; exit 1; }
CPU=$(echo "scale=1; 100 * ($c1 - $c0) / $(getconf CLK_TCK) / ($w1 - $w0)" | bc)
GEND=$(nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader | tr '\n' ';')
# let the requests end by themselves (they report draft_n and acceptance), at most 120 s
for i in $(seq 1 120); do kill -0 $BPID 2>/dev/null || break; sleep 1; done
kill -0 $BPID 2>/dev/null && { say "WARNING: bench still running 120 s after the record, client stopped"; kill $BPID 2>/dev/null; }
kill -0 $P 2>/dev/null && say "server $P still alive" || say "ANOMALY: server $P is gone"
{
  echo "== ms_prof label=$LABEL N=$N seconds=$SEC server_pid=$P main-thread CPU ${CPU}% during the record; GPU util/power at end: $GEND"
  echo "== tokens decoded by all slots during the record: $(( d1 - d0 )) (slots /n_decoded $d0 -> $d1), wall $(echo "$w1 - $w0" | bc) s"
  grep -h '"type": "summary"' $BJ | tail -1 | cut -c1-400
  echo "== perf report by symbol (no children, call graph off)"
  perf report -i $DATA --stdio --no-children --sort symbol -g none --percent-limit 0.4 2>/dev/null | grep -v '^$' | head -80
  echo
  echo "== perf report by shared object"
  perf report -i $DATA --stdio --no-children --sort dso -g none 2>/dev/null | grep -v '^$' | head -30
} > $OUT
say "wrote $OUT ($(wc -l < $OUT) lines), data $DATA"
head -3 $OUT | cut -c1-200
