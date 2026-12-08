# patch_overlap_cuda.py: run from ggml/src/ggml-cuda. Adds the split (start/finish) AllReduce for
# copy-compute overlap to allreduce.cu / allreduce.cuh. Body of the new functions: overlap_impl.cu.inc
import os
HERE = os.path.dirname(os.path.abspath(__file__))
f = 'allreduce.cu'; s = open(f).read()
def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:70])
    s = s.replace(a, b)
rep("""    cudaStream_t streams2[GGML_CUDA_MAX_DEVICES]; // second copy stream: H2D runs beside the peer copy
};""", """    cudaStream_t streams2[GGML_CUDA_MAX_DEVICES]; // second copy stream: H2D runs beside the peer copy

    // Split all-reduce (start / finish) for copy-compute overlap.  The caller splits the producing matmul
    // into token chunks and calls start(k), computes chunk k+1, then finish(k).  Two chunks can be in
    // flight, so every buffer has two halves indexed by parity q.  Only the BF16-wire copy path with
    // peer copy or hybrid copy is split; anything else runs synchronously inside start().
    size_t        ov_half;                                      // bytes per parity half (copy_bytes / 2)
    nv_bfloat16 * ov_bf16[GGML_CUDA_MAX_DEVICES][2];            // persistent BF16 wire buffers
    cudaEvent_t   ov_add_done[GGML_CUDA_MAX_DEVICES][2];        // add of parity q done with dev_tmp half q
    cudaEvent_t   ov_h2d_done[2];                               // hybrid: H2D of parity q done reading host half q
    bool          ov_add_valid[2];
    bool          ov_h2d_valid[2];
    int           ov_slot[2];                                   // event slot used by the start of parity q
    uint64_t      ov_count;
    bool          regular_since_overlap;                        // a regular copy AR ran after the last start()
};""")
rep("""                GGML_LOG_INFO("%s: AllReduce copy-engine path: hybrid (rank %d via host D2H + peer H2D, rank %d by peer copy)\\n",
                              __func__, p->stage_rank, 1 - p->stage_rank);
            }""", """                GGML_LOG_INFO("%s: AllReduce copy-engine path: hybrid (rank %d via host D2H + peer H2D, rank %d by peer copy)\\n",
                              __func__, p->stage_rank, 1 - p->stage_rank);
            }
            if (p->p2p_copy || p->p2p_hybrid) {
                p->ov_half = p->copy_bytes / 2;
                for (size_t i = 0; i < n_devices; ++i) {
                    ggml_cuda_set_device(p->devices[i]);
                    for (int q = 0; q < 2; ++q) {
                        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&p->ov_bf16[i][q]), p->ov_half));
                        CUDA_CHECK(cudaEventCreateWithFlags(&p->ov_add_done[i][q], cudaEventDisableTiming));
                    }
                }
                ggml_cuda_set_device(p->devices[1 - p->stage_rank]);
                for (int q = 0; q < 2; ++q) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&p->ov_h2d_done[q], cudaEventDisableTiming));
                }
            }""")
rep("""        if (p->streams2[i])    { CUDA_CHECK(cudaStreamSynchronize(p->streams2[i])); CUDA_CHECK(cudaStreamDestroy(p->streams2[i])); }""",
"""        if (p->streams2[i])    { CUDA_CHECK(cudaStreamSynchronize(p->streams2[i])); CUDA_CHECK(cudaStreamDestroy(p->streams2[i])); }
        for (int q = 0; q < 2; ++q) {
            if (p->ov_bf16[i][q])     { CUDA_CHECK(cudaFree(p->ov_bf16[i][q])); }
            if (p->ov_add_done[i][q]) { CUDA_CHECK(cudaEventDestroy(p->ov_add_done[i][q])); }
        }""")
rep("""    p->arrival.free();
    delete p;""", """    for (int q = 0; q < 2; ++q) {
        if (p->ov_h2d_done[q]) { CUDA_CHECK(cudaEventDestroy(p->ov_h2d_done[q])); }
    }
    p->arrival.free();
    delete p;""")
rep("""    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {""", """    bool ok = true;
    p->regular_since_overlap = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {""")
ov = open(os.path.join(HERE, 'overlap_impl.cu.inc')).read()
anchor = "\nbool ggml_cuda_ar_allreduce(\n        ggml_cuda_ar_pipeline * p,"
rep(anchor, "\n" + ov + anchor)
rep("""bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {""", """int ggml_cuda_ar_allreduce_start(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return -2;
}
void ggml_cuda_ar_allreduce_finish(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **, int) {
}
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {""")
open(f, 'w').write(s)
h = 'allreduce.cuh'; t = open(h).read()
t += '''
// Split AllReduce for copy-compute overlap.  start() enqueues the BF16 conversion and the copies and returns a
// handle (>= 0); finish(handle) enqueues the wait + add on the compute streams.  At most two starts may be
// outstanding.  When the call does not qualify (small tensor, no P2P copy mode, ...), start() runs the whole
// reduction and returns -1 (finish is then a no-op); -2 means failure.
int  ggml_cuda_ar_allreduce_start(ggml_cuda_ar_pipeline * pipeline, ggml_backend_t * backends, ggml_tensor ** tensors);
void ggml_cuda_ar_allreduce_finish(ggml_cuda_ar_pipeline * pipeline, ggml_backend_t * backends, ggml_tensor ** tensors, int handle);
'''
open(h, 'w').write(t)
print("patched")
