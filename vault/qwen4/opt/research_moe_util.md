# Raising 2-GPU utilization for Qwen4-35B-A3B on llama.cpp (research, 2026-12-04)

Scope: web research plus offline reads of the v1.1.1 source (`llama-upstream/`), fork history (`llama-p2p/`, full git log)
and the existing nsys trace `nsys/fork_gen_121k.sqlite` (fork, layer split, -ub 256, 121K prompt then 256-token decode).
Nothing was built or run on the GPUs.

## 0. What the existing trace already shows (local evidence, read from the sqlite file)

Prefill (seconds 1-25 of the trace, 1 s bins):
- GPU0 busy 66-71 %, GPU1 busy 38-41 %. Sum is about 108 %, which means the two GPUs run almost strictly one after the
  other (layer split, no pipelining). GPU0 has 63 % of all kernel time (17.4 s against 10.2 s).
- Kernel time split, GPU0 / GPU1: MMQ (mul_mat_q + quantize + mm_ids_helper) 66 % / 64 %, FlashAttention 11 % / 13 %,
  QSA lightning indexer 5 % / 6 %, GDN 3 % / 3 %, everything else 15 % / 14 %.
- `mul_mat_q` with grid=84 (84 = SM count of the RTX 5080, i.e. stream-k launches): 66,816 launches, 1.9 s on GPU0.
  `mul_mat_q_stream_k_fixup`: 114,144 + 77,383 launches, 0.84 + 0.56 s. Stream-k overhead is about 8 % of MMQ time.
- GDN runs only `gdn_single` (8,352 launches, 0.54 s on GPU0). The chunked MMA GDN kernel is never used.
- `im2col_kernel` (PLE conv): 600 launches, 0.47 s, GPU0 only (avg 0.79 ms per call).

Decode (last 2 s):
- Both GPUs about 37 % busy. Sum 74 %, so 26 % of the time both GPUs are idle (host gaps).
- 97 % of decode kernels run inside CUDA graphs, but there are 17 `cudaGraphInstantiate`, 33 `cudaGraphExecDestroy` and
  31 `cudaGraphExecUpdate` calls in 2 s (graph churn), 7,426 `cudaStreamSynchronize` (1.19 s of host time blocked).
- D2H 290 MB in 2 s (about 1 MB per step, i.e. full-vocab logits). This trace predates `--backend-sampling`.
- Dominant decode kernels are dense `mul_mat_vec_q` (GPU1 283.8 ms, GPU0 210.8 ms) rather than `mul_mat_vec_q_moe`
  (66.6 / 85.7 ms). GPU1 holds the 248K-vocab output head, which the MTP verify and the MTP draft both evaluate.

Structural consequence: with layer split and a single stream, each GPU can be busy at most about 50 % of the time
unless work is pipelined across GPUs. Removing all host gaps in decode is worth at most about 1.35x (74 % to 100 % summed).
Doubling utilization needs either pipelining (prefill: ubatches, decode: several sequences) or real parallelism (tensor split).

## 1. Prioritized list

### 1. Run prefill at -ub 512 or 1024 by decoupling MoE batch size from the QSA compute buffer (prefill, highest gain)
- Technique: retry -ub 512 at 655K/1M now that `LLAMA_KPOOL_RESERVE_SEQS=1` shrinks the reserve. The earlier -ub 512 OOM
  (iteration 18:53-19:05) was measured before that fix (19:15-19:45). If it still does not fit, chunk the QSA indexer and
  attention over 256-token slices inside a 512/1024-token ubatch, so the MoE and dense matmuls see the large batch while
  the indexer buffers stay at the 256-token size.
- Why: with 256 experts and top-8, tokens per expert = ub x 8 / 256 = 8 at ub 256, 16 at 512, 32 at 1024. The expert
  weights are read once per ubatch, so expert matmuls are weight-bandwidth bound at ub 256. MMQ is 64-66 % of prefill time.
- Evidence: own measurement in RESULTADOS_QWEN4.md: "-ub 512 contra 256: prefill frio 121K 5427 contra 4089" (+33 %).
  PR #31047 (https://github.com/ggml-org/llama.cpp/pull/31047) shows MoE MMQ throughput per ubatch on RTX 5090,
  gemma4 26B.A4B: speedups 1.17 (ub256) to 1.07 (ub4096) from tile changes alone, and the absolute rate rises with ub.
  PR #16512 (https://github.com/ggml-org/llama.cpp/pull/16512), Qwen3 30B-A3B pp4096 on A100: ub256 1875.85 t/s, ub512 2312.54 t/s.
- Applicability: direct. The retry is a flag change. The indexer chunking is a qwen4exp graph change in the fork.
- Effort: low (retry), medium to high (graph chunking, roughly the size of the KPOOL reserve patch plus tests).

### 2. Make pipeline parallelism actually overlap: rebalance -ts and deepen the pipeline with -b (prefill)
- Technique: (a) set -b to 8192 or more with -ub 256/512, so one `llama_decode` call carries 16-32 ubatches instead of 8
  (-b default 2048). (b) Rebalance the layer split by kernel time, not by VRAM: GPU0 currently does 63 % of the kernel
  time. With pipelining, throughput is bounded by the slower stage, so a balanced split raises the ceiling from about
  1.6x (108/68) to close to 2x. (c) Profile once with nsys to confirm GPU0 runs ubatch i+1 while GPU1 runs ubatch i.
- Why: the measured +1.7 % / +4.6 % with LLAMA_PP_ALLOW_OVERRIDES=1 means the stages are not overlapping. Likely causes:
  imbalance, short pipeline (8 ubatches, fill and drain cost one stage each), and per-chunk syncs from the server loop
  and the MTP context that consumes the target hidden states after each batch.
- Evidence: PR #6017 (https://github.com/ggml-org/llama.cpp/pull/6017): 2x A100, llama 7B F16, n_batch 8192 n_ubatch 256,
  pp2048 "about 11405 t/s" against "about 7383 t/s" on previous master (+54 %). The author notes users "must set a larger
  n_batch themselves to see the benefit". Note: pipeline parallelism also costs VRAM (n_copies = GGML_SCHED_MAX_COPIES = 4
  input/compute copies, ggml-backend.cpp:2401), measured +0.5 GB here. Building with -DGGML_SCHED_MAX_COPIES=2 halves that.
- Applicability: direct, layer split stays. VRAM headroom at 1M is the limit.
- Effort: low (flags, one nsys run), medium if the MTP/server per-chunk sync must be moved.

### 3. Drop the redundant `-ot per_layer_token_embd=CPU` (enables PP without the env hack)
- Technique: remove the -ot. In v1.1.1 `per_layer_token_embd` is mapped to `LLM_TENSOR_LAYER_INPUT`
  (llama-arch.cpp:1233) and the input layer is always on the CPU (llama-model.cpp:1944: "there is very little benefit to
  offloading the input layer, so always keep it on the CPU"). The CUDA backend never offloads GET_ROWS
  (`get_op_batch_size` returns 0 for GGML_OP_GET_ROWS, ggml-cuda.cu:4701). So the -ot changes nothing about placement,
  but `!model.has_tensor_overrides()` in llama-context.cpp:567 is what disables pipeline parallelism and the lanes.
- Evidence: source lines above. RESULTADOS_QWEN4.md: "Pipeline paralelo (LLAMA_PP_ALLOW_OVERRIDES=1; o -ot do PLE o desligava)".
- Applicability: direct. Verify in the load log that `per_layer_token_embd` still lands in CPU_Mapped (about 11 GB) and VRAM is unchanged.
- Effort: trivial.

### 4. Remove the CPU split itself: GPU gather of PLE rows from host-mapped memory, or PLE rows as a precomputed input
- Technique A (zero-copy): register the PLE table as pinned and mapped host memory (cudaHostRegister on the mmap, or a
  dedicated "CUDA mapped host" buffer type that the CUDA backend reports as directly addressable) and run the
  get_rows on GPU0 over PCIe 5.0 x16. A ubatch only touches n_tokens x n_heads rows (a few MB), trivial for PCIe.
  The codebase already has a gather kernel that reads mapped host memory: PR #31391 "cuda : gather batched tensor reads
  into mapped host memory" (ggml-cuda/batch-get.cu). Constraint: PR #30449 caps CUDA pinned host *buffers* at 4 GB, so
  register the 11.5 GB table in chunks or register the mmap read-only instead of allocating a pinned buffer.
- Technique B (prefetch): compute the PLE n-gram rows on the CPU outside the graph in a worker thread, one ubatch ahead
  (prefill tokens are known in advance, MTP draft tokens are known before verify), and pass them as an input tensor, the
  way raw embeddings are passed (PR #29622 "support both embd + raw tokens in batch").
- Expected effect: the graph becomes GPU-only. That unlocks the fast async host-input path of PR #30685, which is
  "used without pipeline parallelism only" and skipped for host weights; lanes and PP no longer need overrides; one fewer
  sync per graph evaluation.
- Evidence: PR #30685 (https://github.com/ggml-org/llama.cpp/pull/30685), RTX PRO 6000: gemma-4-26B-A4B `-nkvo 1`
  (a host-split pattern similar to ours) tg128 94.5 -> 105.9 t/s (+12.1 %), pp512 8480 -> 8680 (+2.4 %).
  Qwen3.5-35B-A3B `-ncmoe 40` tg128 40.0 -> 41.2 (+2.8 %). The reviewer saw "no apparent positive effect" on multi-GPU
  with PP, so the gain is mainly in decode.
- Applicability: high, this is the only CPU node in the graph.
- Effort: medium (A: new buffer type plus supports_buft path, about 200-400 lines), medium (B: llama-context input plumbing).

### 5. Cut decode host syncs and CUDA graph churn (decode)
- Technique: (a) find why CUDA graphs are re-instantiated 17 times and updated 31 times in 2 s. MTP alternates graph
  shapes (verify n=2, draft n=1) per backend split, so keep one cached graph per shape (PR #30662 "prevent premature
  eviction of graphs about to be used", PR #28549 "Enable CUDA graph for MTP draft" are in v1.1.1, check the hit rate
  with GGML_CUDA_GRAPH_DEBUG=1). (b) Replace the per-split `cudaStreamSynchronize` between GPU0 and GPU1 with event
  waits (cudaStreamWaitEvent), as the PP path already does. (c) Evaluate verify plus next draft as one graph per iteration.
- Why: 26 % of decode time both GPUs are idle. 7,426 syncs in 2 s on the host.
- Evidence: local trace numbers above. NVIDIA blog on llama.cpp CUDA graphs
  (https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs): remaining gaps "are due to CPU
  activities associated with preparation of the GGML graph and with sampling". Design references for overlapping the
  host loop with GPU work: TensorRT-LLM overlap scheduler (https://nvidia.github.io/TensorRT-LLM/1.2.0/features/overlap-scheduler.html),
  vLLM async scheduling (https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/design/vllm/async-scheduling-and-async-execution.html).
- Applicability: direct, fork-level. Ceiling about 1.35x on decode (host gaps only).
- Effort: (a) low to medium, (b) medium, (c) high.

### 6. Microbatch pipelining across slots for concurrent agents (decode with NP=4)
- Technique: split the active slots into 2 groups and alternate them so GPU0 runs group B while GPU1 runs group A
  (vLLM-style pipeline "virtual engines"). The llama.cpp server packs all slots into one ubatch, so the GPUs still
  alternate.
- Evidence: RESULTADOS_QWEN4.md: PoC ggeorgovassilis #3 "ganho só com vários contextos ou vários decodes por
  sincronização". PR #6017 pipelining is the same mechanism applied to ubatches.
- Applicability: only for the 4-agent case, not single-stream decode.
- Effort: high (server scheduling plus two inflight graphs with separate input copies).

### 7. Smaller draft LM head for MTP (decode)
- Technique: restrict the MTP draft head to a frequency-ranked vocabulary subset (for example the top 32K of 248K tokens).
  Verification keeps the full vocabulary, so the output distribution does not change.
- Why: decode is dominated by dense mul_mat_vec_q, the largest on GPU1 where the output head lives. Each MTP iteration
  reads the full head twice (verify and draft).
- Evidence: FR-Spec (https://arxiv.org/abs/2502.14856, ACL 2025): draft LM head compute cut by 75 %, 1.12x average over
  EAGLE-2, 1.08x on Medusa, no retraining.
- Applicability: good, MTP n-max 1 is already in use. Needs a token-frequency table from the target domain (code, Portuguese).
- Effort: medium (subset head tensor at load time, index remap in the draft sampler).

### 8. Fused MoE gate/up + GLU in MMQ does not cover IQ3_S experts (prefill)
- Technique: check the expert tensor types in the UD-Q3_K_XL GGUF (log shows 48 iq3_s + 32 iq4_xs tensors, which fit
  the 80 gate_up/down expert tensors). `ggml_cuda_mmq_fusion_supported` (mmq.cuh:439) accepts only Q4_K, Q5_K, Q6_K,
  Q8_0, IQ4_XS and NVFP4, so IQ3_S expert matmuls miss the fused path. Options: requantize `ffn_gate_up_exps` to IQ4_XS
  (costs VRAM, conflicts with 1M), or add an IQ3_S fused loader.
- Evidence: PR #31188 (https://github.com/ggml-org/llama.cpp/pull/31188), pp16384 -ub 2048: RTX 5090 Qwen3.6-35B-A3B
  Q4_K_M 15000.3 -> 15852.0 (+5.7 %), UD-Q4_K_M 15030.2 -> 15947.8 (+6.1 %). DGX Spark +9.1 to +17.2 %.
- Applicability: partial, the IQ4_XS experts already get it if they are the gate_up tensors. Confirm with gguf-dump first.
- Effort: low to check, medium to add the IQ3_S loader.

### 9. Stream-k overhead on small MMQ launches (prefill)
- Technique: at ub 256 many matmuls fall below 90 % tile efficiency and go through stream-k plus a fixup kernel
  (mmq.cuh:1567). Measured about 8 % of MMQ time in fixups. Larger ubatches (item 1) remove most of it. Otherwise tune the
  stream-k threshold for sm_120 or fuse small dense projections.
- Evidence: local trace (grid=84 launches 1.9 s, fixups 1.4 s summed). PR #30553 (cap stream-k blocks) and #32067 (skip
  empty MoE tiles) are already in v1.1.1.
- Effort: low (falls out of item 1), medium (kernel tuning).

### 10. Replace the PLE conv im2col with a depthwise conv kernel (prefill, GPU0)
- Technique: the PLE conv weight is loaded as [kern, 1, hc_dim] (a depthwise causal conv1d). It currently runs as
  im2col + matmul. A direct kernel of the `ssm_conv` type (already used by the GDN layers) avoids the im2col buffer.
- Evidence: local trace, im2col 0.47 s = 2.7 % of GPU0 prefill kernel time. Upstream already simplified this path in
  PR #33380 ("avoid the permute copy in the PLE conv"), which is in v1.1.1, so the remaining cost is the im2col itself.
- Effort: low to medium.

### 11. Tensor split / ik_llama "graph" split: only for long-context decode, and only with KV f16
- Technique: per-layer tensor parallelism splits weights and KV, so both GPUs work at the same time.
- Evidence: own A/B: tensor split prefill -37 %, decode -10 % at 196K (KV f16 required, docs/multi-gpu.md line 87).
  Fork tensor P2P variant: prefill 4810 vs 4545 (layer), decode 159 vs 175. ik_llama PR #1022
  (https://github.com/ikawrakow/ik_llama.cpp/pull/1022), GLM-4.5-Air 2x3090: TG at zero context 60.5 (graph) vs 91.8
  (layer), graph overtakes layer at about 20k tokens. With Q8_0 KV at 55k: +66 % PP, +42 % TG. Same thread: 8x RTX 5090
  TG 24.8 vs 138 for layer.
- Applicability: low. The GPU1 link is PCIe 4.0 x4, and the 1M target needs quantized KV, which tensor mode does not support.
- Effort: already measured, no action.

### 12. Expert parallelism: not worth it on this link
- No llama.cpp or ik_llama implementation found. Back of the envelope: dispatch plus combine at ub 256, top-8,
  hidden 2048, bf16 = 256 x 8 x 2048 x 2 B = 8 MB per direction per MoE layer. On PCIe 4.0 x4 (about 7 GB/s) that is
  about 2.3 ms per layer, about 90 ms per ubatch over 40 layers, more than the current ubatch compute. The closest
  upstream work is expert caching/tiering (PR #26563, closed), which targets CPU offload, not 2 GPUs.
- Effort: n/a.

### 13. GDN chunked MMA kernel (prefill, small here)
- The trace runs only `gdn_single`. In v1.1.1 the MMA kernel needs K < n_tokens and, with pending replay, runs only
  without the fused state cache (gated_delta_net.cu around line 495, `rep.st[0] == nullptr`).
- Evidence: PR #29353 (https://github.com/ggml-org/llama.cpp/pull/29353): RTX 5090 Qwen3.5-35B-A3B Q4_K_S pp2048
  12477 -> 14525 (+16.4 %), at short context and -ub 2048. The author notes "the kernel is not used" with MTP drafting
  (K = n_max + 1). Here GDN is only 3 % of prefill kernel time at 121K, so the ceiling is about 3 %.
- Effort: medium. Low priority.

## 2. Already in v1.1.1 / already done (no action)
- CUDA graphs for MoE decode: PR #26802 (only disable graphs when mul_mat_id really syncs, +13 % at 16 parallel
  sequences, Qwen3-30B-A3B RTX 5090). `ggml_cuda_mul_mat_id_needs_sync` returns false for quantized MMQ/MMVQ paths.
- MoE kernels: few-row MMQ for MUL_MAT_ID (#32065), linearized MoE layout (#31047), fused topk-moe (#16130, #32943),
  stream-k caps (#30553, #22298).
- Qwen4/qwen4exp graph work: #27742 (arch), #29824 (masks), #29825 (indexer memory halved), #30640 (fused top-k mask),
  #32650 (fused lightning indexer always on), #32483 (no realloc from n-gram scale), #33380 (PLE conv), #33626 (qwen4).
- Backend sampling: `--backend-sampling` adopted (175 -> 187 tok/s). MTP draft sampling on the backend is on by
  default (`--spec-draft-backend-sampling`, common.h:352, PR #23287).
- KV q4_0 dequant per step: handled by the fork's fused-dequant FA.
- QSA native kernels (2x4ever PR #8): smaller buffers and faster long-context decode, but need KV f16/q8_0, not ported.

## 3. Suggested order
1. Item 3 (drop -ot) together with item 2 (-b 8192, rebalance -ts, GGML_SCHED_MAX_COPIES=2), one nsys run to confirm overlap.
2. Item 1 retry (-ub 512 with LLAMA_KPOOL_RESERVE_SEQS=1), then indexer chunking if it still OOMs.
3. Item 5a (graph churn) and item 4 (remove the CPU split).
4. Items 7, 8, 10 as kernel or model-side follow-ups.
