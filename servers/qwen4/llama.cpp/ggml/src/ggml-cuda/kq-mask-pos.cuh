#include "common.cuh"

// causal KQ mask from positions (GGML_OP_KQ_MASK_POS), see ggml_kq_mask_pos in ggml.h
void ggml_cuda_op_kq_mask_pos(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
