#!/usr/bin/env bash
# soak of the tensor t9 -ub 512 config at 977K with the device address trace, until a failure or N runs: maps the
# address of an MMU fault (Xid 31) to the buffer it falls in. Usage: [N=20] [TAG=soak512] [XTRA="A=1"] [UBARGS="-ub 512 --backend-sampling"] opt/soak512.sh
Q=$MODELS_DIR/qwen4; B=${SBIN:-$Q/bin_wip_t20}; L=$Q/results/pp977.txt; TAG=${TAG:-soak512}
C="GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200 GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
echo "[$(date +%T)] SOAK $TAG start, up $(uptime -p)" >> $L
for i in $(seq 1 ${N:-20}); do
  A=$Q/results/addr_${TAG}_$i.txt; rm -f $A
  PNAME=${TAG}_$i PBIN=$B NPRED=64 PARGS="${UBARGS:--ub 512 --backend-sampling}" XENV="$C GGML_CUDA_ADDR_TRACE=$A $XTRA" $Q/opt/pp977.sh
  if tail -3 $L | grep -q "${TAG}_$i FAILED\|${TAG}_$i LOAD FAILED"; then
    sleep 3
    echo "[$(date +%T)] SOAK $TAG FAILURE at run $i load $(cut -d' ' -f1-3 /proc/loadavg): $(journalctl -k --since '-4 min' --no-pager 2>/dev/null | grep -i 'xid' | tail -1 | sed 's/.*Xid/Xid/' | cut -c1-230)" >> $L
    echo "[$(date +%T)] SOAK $TAG   server: $(grep -iE 'in function|CUDA error:' $Q/results/server_pp977_${TAG}_$i.log | tail -2 | tr '\n' ' ' | cut -c1-260)" >> $L
    break
  fi
done
echo "[$(date +%T)] SOAK $TAG END after $i runs" >> $L
