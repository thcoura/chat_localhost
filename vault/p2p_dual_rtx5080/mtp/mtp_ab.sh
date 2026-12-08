#!/usr/bin/env bash
# mtp_ab.sh: speculative decoding A/B on the real server (np 4, kv-unified, q4_0 KV, YaRN), ctx 131072 so the MTP head fits.
# Each cfg: start server, run every prompt at temp 0 (output must match the base) and "code"/"edit" also at temp 1.0 seed 1.
B=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/src/build/bin; D=$MODELS_DIR/p2p_dual_rtx5080/mtp
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1); CTX=${CTX:-131072}; SCALE=$(python3 -c "print(round(675840/262144, 4))")
log() { echo "[$(date '+%F %T')] $*" >> $D/results.txt; }
pgrep -x llama-server && { log "ABORT: llama-server already running"; exit 1; }
TENV=(GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1)
LAYER=(--split-mode layer -ts 33,31 -ot 'blk\.34\.=CUDA0,blk\.(35|37)\.ffn_.*=CUDA0')
MTPK=(-ctkd q4_0 -ctvd q4_0)
for cfg in ${CFGS:-L_base L_mtp1 L_mtp2 L_mtp3 L_mtp4 L_ngram L_mtp3ng T_base T_mtp2 T_mtp3 T_mtp4}; do
  case $cfg in L_*) E=(X=1); S=("${LAYER[@]}");; T_*) E=("${TENV[@]}"); S=(-sm tensor);; esac
  case ${cfg#*_} in
    base) X=();;
    mtp[0-9]) X=(--spec-type draft-mtp --spec-draft-n-max ${cfg: -1} "${MTPK[@]}");;
    ngram) X=(--spec-type ngram-mod);;
    mtp3ng) X=(--spec-type draft-mtp,ngram-mod --spec-draft-n-max 3 "${MTPK[@]}");;
  esac
  env "${E[@]}" $B/llama-server -m "$M" --alias qwen3.8-27b --jinja --chat-template-file $MODELS_DIR/qwen38_template.jinja \
     -c $CTX -ngl 999 -fa on -ctk q4_0 -ctv q4_0 --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx 262144 \
     --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --host 127.0.0.1 --port 8080 -np 4 --kv-unified "${S[@]}" "${X[@]}" > $D/server_$cfg.log 2>&1 &
  SPID=$!; ok=0
  for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8080/health >/dev/null && { ok=1; break; }; kill -0 $SPID 2>/dev/null || break; sleep 1; done
  log "$cfg load ok=$ok vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
  [ $ok = 1 ] && python3 $D/run_req.py $cfg >> $D/results.txt 2>&1
  kill -TERM $SPID 2>/dev/null; for i in $(seq 1 30); do kill -0 $SPID 2>/dev/null || break; sleep 1; done; kill -0 $SPID 2>/dev/null && kill -KILL $SPID
done
log "MTP AB DONE"
