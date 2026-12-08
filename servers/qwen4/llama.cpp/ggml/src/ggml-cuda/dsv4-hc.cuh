#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused SCALE -> SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);

// SIGMOID -> SCALE -> DSV4_HC_POST (qwen4exp hc_combine, the inject view is strided): see ggml_cuda_op_dsv4_hc_post
void ggml_cuda_op_dsv4_hc_post_gate(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * post, bool gated, float gate_in, float gate_out);
