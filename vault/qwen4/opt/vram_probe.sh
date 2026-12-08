#!/usr/bin/env bash
# VRAM probe: start the 977K prefill of a config, read the VRAM of both GPUs after WAITTOK tokens, stop the server.
# Usage: PNAME=<label> [XENV="A=1"] [PARGS=...] [WAITTOK=60000] opt/vram_probe.sh  -> one line in results/vram_probe.txt
Q=$MODELS_DIR/qwen4; D=$Q/results; O=$D/vram_probe.txt; B=${PBIN:-$Q/bin_wip_t22_ur}
C="GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200 GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
( PNAME=vp_$PNAME PBIN=$B NPRED=1 PARGS="${PARGS:--ub 512 --backend-sampling}" XENV="$C $XENV" $Q/opt/pp977.sh > /dev/null 2>&1 & )
S=$D/server_pp977_vp_$PNAME.log; ok=0
for i in $(seq 1 240); do
  n=$(grep -E 'progress =' $S 2>/dev/null | tail -1 | sed 's/.*n_tokens = *\([0-9]*\).*/\1/')
  [ -n "$n" ] && [ "$n" -ge ${WAITTOK:-60000} ] && { ok=1; break; }
  [ $i -gt 25 ] && ! pgrep -x llama-server >/dev/null && break
  sleep 0.5
done
echo "$(date +%T) $PNAME: $([ $ok = 1 ] && echo "at $n tokens" || echo "DID NOT REACH ${WAITTOK:-60000} tokens ($(grep -iE 'CUDA error:|in function' $S | tail -2 | sed 's/.*E //; s#/ho[m]e/[^ ]*/##' | tr '\n' ' ' | cut -c1-120))") VRAM $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')MiB  rate $(grep -E 'progress =' $S | tail -1 | sed 's/.* \([0-9.]*\) tokens per second/\1/') tok/s" >> $O
for p in $(ps -eo pid,args | grep "opt/pp977.sh" | grep -v grep | awk '{print $1}'); do kill $p; done
SP=$(pgrep -x llama-server); [ -n "$SP" ] && kill -INT $SP; for i in $(seq 1 40); do pgrep -x llama-server >/dev/null || break; sleep 1; done
