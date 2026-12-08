// Local (2026-12-04): 128-column D=256 tile for GQA ratio 6 at ncols2=2, see GGML_CUDA_FATTN_NCOLS128 in fattn.cu.

#include "../fattn-mma-f16.cuh"

DECL_FATTN_MMA_F16_CASE(256, 256, 64, 2, GGML_TYPE_F16, GGML_TYPE_F16);
