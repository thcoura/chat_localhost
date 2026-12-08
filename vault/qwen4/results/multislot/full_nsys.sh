#!/usr/bin/env bash
# full_nsys.sh LABEL [ENV=VALUE ...]: light nsys trace (cuda, --cuda-graph-trace=graph) of the full-context N=4 run
# (ms_full.py, same arguments as the speed runs). Collection only inside 3 windows of WSEC s:
#   P1: round-1 prefill of slot 0 alone (slot 0 progress >= 150000 tokens)
#   P2: round-1 prefill of slot 2 while slots 0/1 may still generate (slot 2 progress >= 100000)
#   G : round-2 generation with the 4 slots warm at full context (4 s after "round2: releasing")
# The server runs under "nsys launch" and is stopped with SIGINT. Speed numbers of this run are NOT valid.
# env: GTRACE=graph|node (node: kernel shares only, use WINS=G WSEC=0.6), WINS="P1 P2 G", NS=4 (number of agents)
set -u
L=$1; shift
D=$MODELS_DIR/qwen4/results/multislot; export TMPDIR=$D/.nsys_tmp; mkdir -p $TMPDIR
SL=$D/full_nsys_server_$L.log; RL=$D/full_nsys_$L.run.log; WSEC=${WSEC:-2}; GTRACE=${GTRACE:-graph}; WINS=${WINS:-P1 P2 G}; NS=${NS:-4}
say() { echo "[$(date +%T)] $*"; }
pgrep -x llama-server > /dev/null && { say "REFUSED: llama-server exists"; exit 1; }
[ -e $RL ] && { say "REFUSED: $RL exists"; exit 1; }
SINCE=$(date '+%Y-%m-%d %H:%M:%S')
nohup nsys launch --session-new=fns_$L --trace=cuda --cuda-graph-trace=$GTRACE \
  env BIN=$MODELS_DIR/qwen4/bin_wip_t45_ur PORT=8081 UB=512 LANES=4 CTX=1048576 "$@" \
  $MODELS_DIR/serve_qwen4_tensor.sh > $SL 2>&1 &
t0=$(date +%s); up=0
while [ $(( $(date +%s) - t0 )) -lt 180 ]; do
  [ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' http://127.0.0.1:8081/health)" = 200 ] && { up=1; break; }
  sleep 2
done
SP=$(pgrep -x llama-server); say "server pid ${SP:-none} up=$up"
[ $up = 1 ] || { say "FAILED to start"; tail -5 $SL; [ -n "$SP" ] && kill -INT $SP; exit 1; }
taskset -c 16-31 python3 -u $MODELS_DIR/qwen4/opt/multislot/ms_full.py $D/full_nsys_$L.jsonl --port 8081 --n $NS \
  --server-pid $SP --label nsys_$L --round2 --save-text --stagger1 2 ${FULL_EXTRA:-} > $RL 2>&1 &
BP=$!
say "client pid $BP"
win() {  # name, condition command
  local name=$1; shift; local t1=$(date +%s)
  until eval "$@"; do
    kill -0 $BP 2>/dev/null || { say "client gone before window $name"; return 1; }
    [ $(( $(date +%s) - t1 )) -gt 600 ] && { say "window $name: condition not met in 600 s"; return 1; }
    sleep 0.5
  done
  nsys start --session=fns_$L -f true -o $D/full_nsys_${L}_$name --sample=none --cpuctxsw=none
  sleep $WSEC
  nsys stop --session=fns_$L
  say "window $name collected; GPU: $(nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader | tr '\n' ' ')"
}
prog() { grep -E "id  $1 \| task [0-9]+ \| prompt processing" $SL | tail -1 | sed 's/.*n_tokens = *\([0-9]*\).*/\1/'; }
for w in $WINS; do
  case $w in
    P1) win P1 '[ "$(prog 0)" != "" ] && [ "$(prog 0)" -ge 150000 ]';;
    P2) win P2 '[ "$(prog 2)" != "" ] && [ "$(prog 2)" -ge 100000 ]';;
    G) win G 'grep -q "round2: releasing" $RL && sleep 4';;
  esac
done
t1=$(date +%s); while kill -0 $BP 2>/dev/null; do [ $(( $(date +%s) - t1 )) -gt 600 ] && { say "client still running after 600 s"; break; }; sleep 1; done
tail -16 $RL
kill -INT $SP
for i in $(seq 1 120); do kill -0 $SP 2>/dev/null || break; sleep 1; done
kill -0 $SP 2>/dev/null && say "WARNING: server $SP alive 120 s after SIGINT (no SIGKILL)" || say "server stopped"
nsys shutdown --session=fns_$L 2>/dev/null
x=$(journalctl -k --since "$SINCE" --no-pager 2>/dev/null | grep -c "NVRM: Xid"); say "Xid lines since start: ${x:-0}"
for w in P1 P2 G; do
  f=$D/full_nsys_${L}_$w
  [ -f $f.nsys-rep ] && nsys export -t sqlite -f true -o $f.sqlite $f.nsys-rep > /dev/null 2>&1
  if [ -f $f.sqlite ]; then
    if [ $GTRACE = node ]; then
      st=$(sqlite3 $f.sqlite "SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id WHERE k.deviceId=0 AND s.value LIKE 'top_k_sample_finish%'" 2>/dev/null)
      python3 $D/kern_share.py $f.sqlite $(( ${st:-2} / 2 )) 40 > $f.txt 2>&1
    elif [ $w = G ]; then python3 $MODELS_DIR/qwen4/nsys/gen_cycle.py $f.sqlite > $f.txt 2>&1
    else python3 $MODELS_DIR/qwen4/nsys/pp_cycle.py $f.sqlite > $f.txt 2>&1; fi
  fi
done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
say "FULL_NSYS_END"
