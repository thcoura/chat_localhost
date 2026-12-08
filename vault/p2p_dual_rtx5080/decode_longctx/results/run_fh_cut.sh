#!/usr/bin/env bash
# cut the fast host input A/B to the essential pair (user order 2026-12-04): wait for the base MTP3 v10 p300k, stop the queue, run only _fh
cd $MODELS_DIR/p2p_dual_rtx5080/decode_longctx; M=tensor_fa_mtp3_pm_so_g2_ev_dw_gr_b8192
until grep -q "\] $M p300k " results/decode_ab2.txt; do sleep 5; done
kill 884755 884757 2>/dev/null; sleep 2
SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && /8080|8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
while pgrep -x llama-server >/dev/null; do sleep 2; done
echo "=== fast host input A/B cut to essential pair $(date '+%F %T')" >> results/decode_ab2.txt
CFGS="${M}_fh" PROMPTS="p128k p300k" ./decode_ab6.sh
