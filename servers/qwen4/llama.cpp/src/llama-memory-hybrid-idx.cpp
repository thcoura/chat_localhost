#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <chrono>
#include <cassert>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <type_traits>

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        // (compact pooled keys: the pooled key leaves the row, see pooled_compact)
        const bool compact = llama_kpool_compact() && unified && model.hparams.indexer_kpool > 0 &&
            model.hparams.indexer_kpool_row == 2 && model.hparams.indexer_kpool_by_order;
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size *
            (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row - (compact ? 1 : 0) : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_");
    }()) {
    if (mem_idx && hparams_idx.n_embd_head_k_full == model.hparams.indexer_head_size && model.hparams.indexer_kpool > 0 &&
            model.hparams.indexer_kpool_row == 2) {
        pooled_init(model, no_alloc, type_k, kv_size);
    }
}

void llama_memory_hybrid_idx::pooled_init(const llama_model & model, bool no_alloc, ggml_type type_k, uint32_t kv_size) {
    const uint32_t kpool   = get_kpool();
    const uint32_t n_cells = std::max(kv_size, mem_idx->get_size());
    auto & ps = pstore;
    ps.n_real = n_cells/kpool + 1;
    ps.owner.assign(ps.n_real, -1);
    ps.nref.assign(ps.n_real, 0);
    ps.slot_of.assign(n_cells, -1);

    // one table per indexer layer, on the buffer type of that layer's cache
    std::map<ggml_backend_buffer_type_t, std::vector<int32_t>> by_buft;
    for (int32_t il = 0; il < (int32_t) model.hparams.n_layer_all; ++il) {
        ggml_tensor * k = nullptr;
        try {
            k = mem_idx->get_k_storage(il);
        } catch (const std::out_of_range &) {
            continue;
        }
        if (k == nullptr || k->buffer == nullptr) {
            continue;
        }
        by_buft[ggml_backend_buffer_get_type(k->buffer)].push_back(il);
    }
    size_t bytes = 0;
    for (auto & [buft, ils] : by_buft) {
        ggml_init_params params = {
            /*.mem_size   =*/ ils.size()*ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx { ggml_init(params) };
        GGML_ASSERT(ctx != nullptr);
        for (int32_t il : ils) {
            ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), type_k, model.hparams.indexer_head_size, ps.n_real + pooled_store::N_PAD);
            ggml_format_name(t, "cache_idx_p_l%d", il);
            ps.t[il] = t;
        }
        ggml_backend_buffer_ptr buf = llama_memory_bufs::alloc_buf(ctx.get(), buft, no_alloc, "indexer pooled keys");
        GGML_ASSERT(buf != nullptr);
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
        bytes += ggml_backend_buffer_get_size(buf.get());
        ps.ctxs.push_back(std::move(ctx));
        ps.bufs.push_back(std::move(buf));
    }
    LLAMA_LOG_INFO("%s: compact pooled keys (LLAMA_KPOOL_COMPACT): %u slots per layer, %zu layers, %.2f MiB\n", __func__,
            ps.n_real, ps.t.size(), bytes/1024.0/1024.0);

    static const bool devtab_env = [] { const char * e = getenv("LLAMA_KPOOL_DEVTAB"); return e && atoi(e) != 0; }();
    if (!devtab_env || by_buft.size() != 1 || mem_idx->get_n_stream() != 1) {
        return;
    }
    auto & dt = devtab;
    dt.n_seq   = mem_idx->get_n_seq_max();
    dt.cap_seq = n_cells/kpool + 1;
    {
        ggml_init_params params = {
            /*.mem_size   =*/ 2*ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx { ggml_init(params) };
        GGML_ASSERT(ctx != nullptr);
        dt.slot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1,     (int64_t) dt.n_seq*dt.cap_seq);
        dt.mem  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, kpool, (int64_t) dt.n_seq*dt.cap_seq);
        ggml_format_name(dt.slot, "cache_idx_t_l0");
        ggml_format_name(dt.mem,  "cache_idx_t_l1");
        ggml_backend_buffer_ptr buf = llama_memory_bufs::alloc_buf(ctx.get(), by_buft.begin()->first, no_alloc, "indexer pool tables");
        GGML_ASSERT(buf != nullptr);
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
        LLAMA_LOG_INFO("%s: device pool tables (LLAMA_KPOOL_DEVTAB): %u sequences x %u pools, %.2f MiB\n", __func__,
                dt.n_seq, dt.cap_seq, ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
        dt.ctxs.push_back(std::move(ctx));
        dt.bufs.push_back(std::move(buf));
    }
}

ggml_tensor * llama_memory_hybrid_idx::get_pooled_storage(int32_t il) const {
    return pstore.t.at(il);
}

int32_t llama_memory_hybrid_idx::pslot_get(int64_t cell) const {
    const auto & ps = pstore;
    if (cell < 0 || cell >= (int64_t) ps.slot_of.size()) {
        return -1;
    }
    const int32_t s = ps.slot_of[cell];
    return s >= 0 && ps.owner[s] == (int32_t) cell && ps.nref[s] > 0 ? s : -1;
}

bool llama_memory_hybrid_idx::pslot_acquire(uint32_t rep) {
    auto & ps = pstore;
    const int32_t pref = (int32_t) (rep / get_kpool());
    int32_t s = ps.slot_of[rep];
    if (s >= 0 && ps.owner[s] == (int32_t) rep) {
        // the pool comes back to the slot its rep cell kept, or shares it with a live pool over the same rep cell: the
        // pool of another sequence that the same layout update drops later (a cell freed by a rejected draft or a seq_rm
        // and taken by a lower sequence id), or a seq_cp-shared cell. Count the users so that drop keeps the slot
        GGML_ASSERT(ps.nref[s] < UINT16_MAX);
        if (ps.nref[s]++ == 0) {
            ps.n_nonpref += s != pref;
        }
        return true;
    }
    s = pref;
    if (ps.owner[s] >= 0 && ps.nref[s] > 0) {
        // taken by a live pool (pools of cells that are not consecutive): any slot without a live pool
        for (uint32_t i = 0; i < ps.n_real; ++i, ps.cursor = (ps.cursor + 1) % ps.n_real) {
            if (ps.owner[ps.cursor] < 0 || ps.nref[ps.cursor] == 0) {
                break;
            }
        }
        s = (int32_t) ps.cursor;
        // at most n_cells / kpool live pools once the update is done, but a lower sequence pushes before a higher one
        // pops: a pool on cells that a higher sequence freed (a restore, a new prompt after seq_rm) can find every slot
        // still held when the cache is nearly full. The caller acquires it again after all the pops.
        if (ps.owner[s] >= 0 && ps.nref[s] > 0) {
            return false;
        }
        ps.n_nonpref++;
    }
    if (ps.owner[s] >= 0) {
        ps.slot_of[ps.owner[s]] = -1;
    }
    ps.owner[s]     = (int32_t) rep;
    ps.nref[s]      = 1;
    ps.slot_of[rep] = s;
    return true;
}

void llama_memory_hybrid_idx::pslot_release(uint32_t rep) {
    auto & ps = pstore;
    const int32_t s = ps.slot_of[rep];
    if (s >= 0 && ps.owner[s] == (int32_t) rep && ps.nref[s] > 0) {
        if (--ps.nref[s] == 0) {
            ps.n_nonpref -= s != (int32_t) (rep / get_kpool());
        }
    }
}

bool llama_memory_hybrid_idx::pslot_diag_take(llama_seq_id seq_id, llama_kpool_slot_diag & out) {
    if (!pooled_compact() || seq_id < 0 || seq_id >= (llama_seq_id) LLAMA_MAX_SEQ) {
        return false;
    }
    out = pdiag[seq_id];
    pdiag[seq_id] = llama_kpool_slot_diag();
    return true;
}

bool llama_kpool_slot_diag_take(llama_context * ctx, llama_seq_id seq_id, llama_kpool_slot_diag * out) {
    if (!llama_kpool_slot_diag_on() || ctx == nullptr || out == nullptr) {
        return false;
    }
    auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx));
    return mem != nullptr && mem->pslot_diag_take(seq_id, *out);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    if (prep_hook) {
        prep_hook();
    }
    if (seq_edit_hook) {
        seq_edit_hook(-1);
    }
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (prep_hook) {
        prep_hook();
    }
    if (seq_edit_hook) {
        // a removal past the last position (or before the first) frees nothing
        const bool noop = seq_id >= 0 && [&] {
            const llama_pos pmax = seq_pos_max(seq_id);
            return pmax < 0 || (p0 >= 0 && p0 > pmax) || (p1 >= 0 && p1 <= seq_pos_min(seq_id));
        }();
        if (!noop) {
            seq_edit_hook(seq_id);
        }
    }
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (prep_hook) {
        prep_hook();
    }
    if (seq_edit_hook) {
        seq_edit_hook(seq_id_src);
        seq_edit_hook(seq_id_dst);
    }
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");
    devtab.shared = true;

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    if (prep_hook) {
        prep_hook();
    }
    if (seq_edit_hook) {
        seq_edit_hook(-1);
    }
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (prep_hook) {
        prep_hook();
    }
    if (seq_edit_hook) {
        seq_edit_hook(seq_id);
    }
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (prep_hook) {
        prep_hook();
    }
    if (seq_edit_hook) {
        seq_edit_hook(seq_id);
    }
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_pos llama_memory_hybrid_idx::seq_pos_min(llama_seq_id seq_id) const {
    if (prep_hook) {
        prep_hook();
    }
    return llama_memory_hybrid::seq_pos_min(seq_id);
}

llama_pos llama_memory_hybrid_idx::seq_pos_max(llama_seq_id seq_id) const {
    if (prep_hook) {
        prep_hook();
    }
    return llama_memory_hybrid::seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if (prep_hook) {
        prep_hook();
    }
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (prep_hook) {
        prep_hook();
    }
    if (seq_edit_hook) {
        seq_edit_hook(seq_id);
    }
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    if (prep_hook) {
        prep_hook();
    }
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;
        // per pool: when it was pushed (llama_memory_hybrid_idx::pool_birth_ctr), increasing along the pools
        std::vector<uint64_t> pool_birth;
        // per pool: 1 when its members are not the consecutive cells rep - kpool + 1 .. rep, and their count
        std::vector<uint8_t>  pool_nc;
        uint32_t              n_nc = 0;
        // per pool: the stream local rep cell (last member) and its position, kept with pools for set_input_kpool
        std::vector<uint32_t>  pool_rep;
        std::vector<llama_pos> pool_end;
        // positions i > 0 whose cell is not cells[i - 1].second + 1: 0 when the sequence holds consecutive cells
        uint32_t n_gaps = 0;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    std::vector<uint64_t> new_list; // the marked pools as seq << 32 | pool index, for the set_input_kpool fast path
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
};

namespace {

// The last padded pool is always unused.
// Geometric padding (LLAMA_KV_PAD_GEOM=D, or LLAMA_KPOOL_PAD_GEOM for the pools alone): pad to the KV step of the cells the
// pools cover, max(256, 2^floor(log2 cells) / D) cells, divided by kpool, so n_pool changes with n_kv (llama_kv_cache
// get_n_kv) and the graph is reused over many ubatches (at most ~2/D more pools, all masked). 0 (default) pads to 64
uint32_t kpool_pad(uint32_t n_pool, uint32_t kpool, uint32_t n_kv = 0) {
    static const uint32_t geom = [] {
        const char * e = getenv("LLAMA_KPOOL_PAD_GEOM");
        if (!e) {
            e = getenv("LLAMA_KV_PAD_GEOM");
        }
        return e ? (uint32_t) atoi(e) : 0u;
    }();
    uint32_t step = 64u;
    if (geom > 0 && kpool > 0) {
        const uint64_t cells = (uint64_t) (n_pool + 1)*kpool;
        uint64_t p2 = 1;
        while (p2*2 <= cells) {
            p2 *= 2;
        }
        const uint32_t step_cells = std::max<uint32_t>(256u, GGML_PAD((uint32_t) (p2/geom), 256u));
        step = std::max<uint32_t>(64u, step_cells/kpool);
    }
    // follow the indexer cache's n_kv (same geometric steps) when it covers the pools, so both change in the same ubatch
    if (geom > 0 && kpool > 0 && n_kv/kpool >= n_pool + 1) {
        return std::max<uint32_t>(GGML_PAD(n_pool + 1, 64u), n_kv/kpool);
    }
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, step));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

void llama_memory_hybrid_idx::pslot_diag_ubatch(const std::vector<uint64_t> & news, const int64_t * new_slots,
        const int32_t * pool_slots, const std::array<uint8_t, LLAMA_MAX_SEQ> & in_ub) const {
    const auto & ps  = pstore;
    const auto & lay = *kpool_lay;
    for (size_t i = 0; i < news.size(); ++i) {
        if (new_slots[i] >= (int64_t) ps.n_real) {
            pdiag[news[i] >> 32].n_pad_write++;
        }
    }
    if (pdiag_stamp.size() < ps.n_real) {
        pdiag_stamp.assign(ps.n_real, 0);
        pdiag_gen = 0;
    }
    if (++pdiag_gen == 0) {
        std::fill(pdiag_stamp.begin(), pdiag_stamp.end(), 0);
        pdiag_gen = 1;
    }
    // the scored pools: the sequences of the ubatch in order, each with all its pools (set_input_kpool)
    uint32_t p = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        if (!in_ub[s] || sq.pools.empty()) {
            continue;
        }
        auto & d = pdiag[s];
        uint64_t bad = 0;
        for (const uint32_t rep : sq.pool_rep) {
            const int32_t sl = ps.slot_of[rep];
            if (sl < 0 || ps.owner[sl] != (int32_t) rep) {
                d.n_missing++;
                bad++;
            } else if (!pslot_live(sl)) {
                d.n_dead++;
                bad++;
            } else {
                if (pdiag_stamp[sl] == pdiag_gen) {
                    d.n_shared++;
                    bad++;
                }
                pdiag_stamp[sl] = pdiag_gen;
            }
            if (pool_slots != nullptr && pool_slots[p] >= (int32_t) ps.n_real) {
                d.n_pad_read++;
            }
            ++p;
        }
        d.n_read += sq.pool_rep.size();
        d.n_ubatch++;
        d.n_ubatch_bad += bad > 0;
        d.max_bad = std::max(d.max_bad, bad);
    }
}

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

void llama_memory_hybrid_idx::devtab_sync(llama_seq_id s) {
    auto & dt = devtab;
    GGML_ASSERT(dt.slot != nullptr && s >= 0 && (uint32_t) s < dt.n_seq);
    const auto &   sq    = kpool_layout_get().seqs[s];
    const uint32_t kpool = get_kpool();
    const uint32_t n     = (uint32_t) sq.pools.size();
    GGML_ASSERT(n <= dt.cap_seq);

    // the births increase along the pools: the first pool born after the last sync is the first changed one
    const uint32_t n_old = std::min(dt.n_synced[s], n);
    const uint32_t c = (uint32_t) (std::upper_bound(sq.pool_birth.begin(), sq.pool_birth.begin() + n_old, dt.ver_synced[s]) - sq.pool_birth.begin());
    if (c < n) {
        const size_t m = n - c;
        auto & stage = dt.stage[s];
        stage.resize(m*(1 + kpool));
        int32_t * slots = stage.data();
        int32_t * mems  = slots + m;
        for (size_t i = 0; i < m; ++i) {
            const uint32_t pi = c + (uint32_t) i;
            const int32_t  sl = pslot_get(sq.pool_rep[pi]);
            GGML_ASSERT(sl >= 0);
            slots[i] = sl;
            for (uint32_t k = 0; k < kpool; ++k) {
                mems[i*kpool + k] = (int32_t) sq.cells[sq.pools[pi] + k].second;
            }
        }
        const size_t row0 = (size_t) s*dt.cap_seq + c;
        ggml_backend_tensor_set(dt.slot, slots, row0*sizeof(int32_t),       m*sizeof(int32_t));
        ggml_backend_tensor_set(dt.mem,  mems,  row0*kpool*sizeof(int32_t), m*kpool*sizeof(int32_t));
    }
    dt.n_synced[s]   = n;
    dt.ver_synced[s] = pool_birth_ctr;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    const bool compact = pooled_compact(); // unified cache: the stream local cells are the cells
    const bool diag = compact && llama_kpool_slot_diag_on();
    auto push_pool = [kpool, compact, diag, this](llama_seq_id s, kpool_layout::seq & sq, uint32_t j) {
        uint8_t nc = 0;
        for (uint32_t k = 1; k < kpool; ++k) {
            nc |= sq.cells[j + k].second != sq.cells[j].second + k;
        }
        sq.pools.push_back(j);
        sq.pool_birth.push_back(++pool_birth_ctr);
        sq.pool_nc.push_back(nc);
        sq.pool_rep.push_back(sq.cells[j + kpool - 1].second);
        sq.pool_end.push_back(sq.cells[j + kpool - 1].first);
        sq.n_nc += nc;
        if (compact) {
            if (diag) {
                const int32_t s0 = pstore.slot_of[sq.pool_rep.back()];
                if (s0 >= 0 && pstore.owner[s0] == (int32_t) sq.pool_rep.back() && pslot_live(s0)) {
                    pdiag[s].n_share_acq++;
                }
            }
            if (!pslot_acquire(sq.pool_rep.back())) {
                pslot_pending.push_back(sq.pool_rep.back());
            }
        }
    };

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                for (auto g = std::max(cut, sq.cells.begin() + 1); g < sq.cells.end(); ++g) {
                    sq.n_gaps -= g->second != (g - 1)->second + 1;
                }
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.n_nc -= sq.pool_nc.back();
                    sq.pool_nc.pop_back();
                    if (compact) {
                        pslot_release(sq.pool_rep.back());
                    }
                    sq.pool_rep.pop_back();
                    sq.pool_end.pop_back();
                    sq.pool_birth.pop_back();
                    sq.pools.pop_back();
                }
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                if (!sq.cells.empty()) {
                    sq.n_gaps += it->second != sq.cells.back().second + 1;
                }
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.n_gaps = 0;
            for (size_t i = 1; i < sq.cells.size(); ++i) {
                sq.n_gaps += sq.cells[i].second != sq.cells[i - 1].second + 1;
            }
            sq.pools.clear();
            sq.pool_birth.clear();
            sq.pool_nc.clear();
            for (uint32_t rep : sq.pool_rep) {
                if (compact) {
                    pslot_release(rep);
                }
            }
            sq.pool_rep.clear();
            sq.pool_end.clear();
            sq.n_nc    = 0;
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                push_pool(s, sq, (uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    push_pool(s, sq, (uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    // pools pushed before the pops of higher sequences freed their slots
    for (uint32_t rep : pslot_pending) {
        const bool ok = pslot_acquire(rep);
        GGML_ASSERT(ok); // there are at most n_cells / kpool live pools
    }
    pslot_pending.clear();

    return lay;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        const auto * idx = mem->get_mem_idx();
        // LLAMA_KPOOL_RESERVE_SEQS=N: reserve as if at most N sequences shared each cell (default: n_seq_max). The default
        // covers seq_cp-shared cells, where every sequence keeps its own pools over the same cells; a server whose slots never
        // share cells needs about one set of pools, and with 4 slots at 1M context the default reserves 4x the pools
        // (~3 GB of indexer intermediates per GPU). A larger real graph still works: ggml-alloc grows the buffer.
        static const int64_t reserve_seqs_env = [] {
            const char * e = getenv("LLAMA_KPOOL_RESERVE_SEQS");
            return e ? (int64_t) atoi(e) : (int64_t) 0;
        }();
        const uint64_t reserve_seqs = reserve_seqs_env > 0 ? std::min<uint64_t>(reserve_seqs_env, idx->get_n_seq_max()) : idx->get_n_seq_max();
        const uint64_t n_pool_max = uint64_t(idx->get_size() / mem->get_kpool()) * reserve_seqs + idx->get_n_seq_max();
        GGML_ASSERT(n_pool_max <= UINT32_MAX - 64);
        st.n_pool_real = std::max(st.n_pool_real, uint32_t(n_pool_max));
        st.n_pool_ub   = st.n_pool_real;
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() {
    // hand the k-pool scratch back to the memory for the next decode (see kpool_build_state)
    if (kpool_st && mem != nullptr && !kpool_st->rep_gen.empty()) {
        mem->kpool_cache_is_new.swap(kpool_st->is_new);
        mem->kpool_cache_rep_gen.swap(kpool_st->rep_gen);
        mem->kpool_cache_gen = kpool_st->generation;
    }
}

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        // tokens of several sequences share cells: a pool's slot can then change without a pop (see devtab_ready)
        const auto & ub = get_ubatch();
        for (uint32_t i = 0; i < ub.n_tokens; ++i) {
            if (ub.n_seq_id[i] > 1) {
                mem->devtab_mark_shared();
                break;
            }
        }
        mem->kpool_layout_update();
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch());
        i_kpool  = i_cur;
    }

    return res;
}

struct llama_memory_hybrid_idx_context::prep_snapshot {
    llama_kv_cache::prep_snap attn;
    llama_kv_cache::prep_snap idx;
    bool has_idx = false;

    // the recurrent cells are few (one per sequence and rollback snapshot), they are kept whole
    uint32_t r_head = 0;
    uint32_t r_used = 0;
    uint32_t r_n    = 0;
    int32_t  r_rs_z = -1;
    std::vector<uint32_t> r_rs_idx;
    std::vector<llama_memory_recurrent::mem_cell> r_cells;
};

bool llama_memory_hybrid_idx_context::prep_supported() const {
    if (mem == nullptr || get_status() != LLAMA_MEMORY_STATUS_SUCCESS || i_cur != 0) {
        return false;
    }
    const auto * attn = get_attn();
    if (attn == nullptr || attn->get_n_ubatches() != 1 || !attn->get_kv()->prep_cells_free(attn->get_sinfo_cur())) {
        return false;
    }
    const auto * idx = get_idx();
    if (idx != nullptr && !idx->get_kv()->prep_cells_free(idx->get_sinfo_cur())) {
        return false;
    }
    // a token of several sequences marks the device tables as shared, which a drop cannot undo
    const auto & ub = get_ubatch();
    for (uint32_t i = 0; i < ub.n_tokens; ++i) {
        if (ub.n_seq_id[i] != 1) {
            return false;
        }
    }
    return true;
}

std::shared_ptr<llama_memory_hybrid_idx_context::prep_snapshot> llama_memory_hybrid_idx_context::prep_save() const {
    auto snap = std::make_shared<prep_snapshot>();
    const auto * attn = get_attn();
    attn->get_kv()->prep_save(attn->get_sinfo_cur(), snap->attn);
    const auto * idx = get_idx();
    if (idx != nullptr) {
        idx->get_kv()->prep_save(idx->get_sinfo_cur(), snap->idx);
        snap->has_idx = true;
    }
    const auto * r = mem->get_mem_recr();
    snap->r_head   = r->head;
    snap->r_used   = r->used;
    snap->r_n      = r->n;
    snap->r_rs_z   = r->rs_z;
    snap->r_rs_idx = r->rs_idx;
    snap->r_cells  = r->cells;
    return snap;
}

void llama_memory_hybrid_idx_context::prep_restore(const prep_snapshot & snap) {
    const auto * attn = get_attn();
    attn->get_kv()->prep_restore(attn->get_sinfo_cur(), snap.attn);
    const auto * idx = get_idx();
    if (idx != nullptr && snap.has_idx) {
        idx->get_kv()->prep_restore(idx->get_sinfo_cur(), snap.idx);
    }
    auto * r = mem->get_mem_recr();
    r->head   = snap.r_head;
    r->used   = snap.r_used;
    r->n      = snap.r_n;
    r->rs_z   = snap.r_rs_z;
    r->rs_idx = snap.r_rs_idx;
    r->cells  = snap.r_cells;

    // the pool layout took the cells of the ubatch: the next layout update drops what follows the first position of each
    // sequence and groups it again, the path of a rejected draft (seq_rm)
    if (mem->get_mem_idx() != nullptr) {
        const auto & ub = get_ubatch();
        std::array<llama_pos, LLAMA_MAX_SEQ> p0;
        p0.fill(llama_memory_hybrid_idx::POS_CLEAN);
        for (uint32_t i = 0; i < ub.n_tokens; ++i) {
            const llama_seq_id s = ub.seq_id[i][0];
            p0[s] = std::min(p0[s], ub.pos[i]);
        }
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (p0[s] != llama_memory_hybrid_idx::POS_CLEAN) {
                mem->prep_stale(s, p0[s]);
            }
        }
    }
}

void llama_memory_hybrid_idx_context::prep_set_tokens(const llama_ubatch & ub) {
    const auto * attn = get_attn();
    attn->get_kv()->prep_set_tokens(attn->get_sinfo_cur(), ub);
    const auto * idx = get_idx();
    if (idx != nullptr) {
        idx->get_kv()->prep_set_tokens(idx->get_sinfo_cur(), ub);
    }
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd, ggml_tensor * pooled_table) : ctx(ctx) {
    if (pooled_table != nullptr) {
        // compact pooled keys: the rows are the per-token part, the pooled keys are the rows of their own table
        GGML_ASSERT(k->ne[0] > 0 && k->ne[0] % n_embd == 0 && pooled_table->ne[0] == n_embd);
        key_gate = ggml_view_2d(ctx, k, k->ne[0], k->ne[1]*k->ne[2], k->nb[1], 0);
        pooled   = pooled_table;
        return;
    }
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd,
            mem->pooled_compact() ? mem->get_pooled_storage(il) : nullptr);
}

bool llama_memory_hybrid_idx_context::kpool_compact() const {
    return mem != nullptr && mem->pooled_compact();
}

int32_t llama_memory_hybrid_idx_context::kpool_slot(int64_t cell, uint32_t & n_pad) const {
    const int32_t s = mem->pslot_get(cell);
    return s >= 0 ? s : mem->pslot_pad(n_pad++);
}

void llama_memory_hybrid_idx_context::kpool_slot_diag(const int64_t * new_slots, const int32_t * pool_slots, const llama_ubatch * ubatch) const {
    std::vector<uint64_t> news = kpool_cur().new_list;
    std::sort(news.begin(), news.end()); // the order set_input_kpool lists the new pools in
    std::array<uint8_t, LLAMA_MAX_SEQ> in_ub {};
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }
    mem->pslot_diag_ubatch(news, new_slots, pool_slots, in_ub);
}

// every pool of the layout is made of consecutive cells (unified cache): the member cells follow from the rep cell
bool llama_memory_hybrid_idx_context::kpool_contiguous() const {
    if (mem == nullptr || mem->get_mem_idx() == nullptr || mem->get_mem_idx()->get_n_stream() != 1) {
        return false;
    }
    const auto & lay = mem->kpool_layout_get();
    for (const auto & sq : lay.seqs) {
        if (sq.n_nc != 0) {
            return false;
        }
    }
    return true;
}

// the ubatch's single sequence holds consecutive cells from its first one, its pools start there (in order grouping):
// pool p ends at cell base + kpool*p + kpool - 1. Returns the base, -1 when that does not hold or the padded pools would
// read past the cache
int64_t llama_memory_hybrid_idx_context::kpool_affine_base(const llama_ubatch & ub, uint32_t n_pool) const {
    if (mem == nullptr || mem->get_mem_idx() == nullptr || mem->get_mem_idx()->get_n_stream() != 1 ||
            !mem->get_kpool_by_order() || ub.n_seqs_unq != 1 || ub.seq_id_unq == nullptr || !mem->kpool_layout_ready()) {
        return -1;
    }
    const auto & sq = mem->kpool_layout_get().seqs[ub.seq_id_unq[0]];
    if (sq.cells.empty() || sq.n_gaps != 0 || sq.n_nc != 0) {
        return -1;
    }
    // compact pooled keys: pool p must sit in the slot (base + kpool - 1) / kpool + p
    if (mem->pooled_compact() && !mem->pslot_all_preferred()) {
        return -1;
    }
    const int64_t base  = sq.cells[0].second;
    const int64_t kpool = mem->get_kpool();
    if (base + kpool*(int64_t) n_pool > (int64_t) mem->get_mem_idx()->get_size()) {
        return -1;
    }
    return base;
}

bool llama_memory_hybrid_idx_context::kpool_devtab(const llama_ubatch & ub) const {
    if (mem == nullptr || !mem->devtab_ready() || !mem->pooled_compact() || !mem->get_kpool_by_order() || !mem->kpool_layout_ready()) {
        return false;
    }
    for (uint32_t i = 0; i < ub.n_seqs_unq; ++i) {
        if (ub.seq_id_unq[i] < 0 || (uint32_t) ub.seq_id_unq[i] >= mem->devtab_n_seq()) {
            return false;
        }
    }
    return true;
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_devtab_table(bool members) const {
    return mem->devtab_table(members);
}

void llama_memory_hybrid_idx_context::kpool_devtab_pad(ggml_tensor * desc, uint32_t n_pad) const {
    int32_t * d = (int32_t *) desc->data;
    // the padding pools take kpool_slot(dummy cell): its own slot when the cell is a rep, else the padding slots in turn
    const int32_t s = mem->pslot_get(d[2]);
    if (s >= 0) {
        d[1] = 0;
        d[2] = s;
        d[3] = 0;
        d[4] = 1;
    } else {
        d[1] = 1;
        d[2] = (int32_t) mem->pslot_n_real();
        d[3] = (int32_t) n_pad;
        d[4] = (int32_t) llama_memory_hybrid_idx::pslot_n_pad();
    }
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    st.new_list.clear();
    if (st.rep_gen.empty() && !mem->kpool_cache_rep_gen.empty()) {
        // reuse the scratch of the previous decode: stale entries hold older generations, never equal to the next one
        st.is_new.swap(mem->kpool_cache_is_new);
        st.rep_gen.swap(mem->kpool_cache_rep_gen);
        st.generation = mem->kpool_cache_gen;
    }
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        if (st.rep_gen[rep] != st.generation) {
            st.rep_gen[rep] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            st.new_list.push_back((uint64_t) s << 32 | (uint64_t) k);
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = kv_size / kpool * idx->get_n_seq_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real, kpool) - 1, n_pool_max})});
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_ub, mem->get_kpool(), get_idx()->get_n_kv());
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos, ggml_tensor * devtab_desc) const {
    // LLAMA_KPOOL_TIMING=1: log the host time of this function every 256 calls (average)
    static const bool timing = [] { const char * e = getenv("LLAMA_KPOOL_TIMING"); return e && atoi(e) != 0; }();
    struct kpool_timer {
        bool on; uint32_t n_pool; std::chrono::steady_clock::time_point t0;
        ~kpool_timer() {
            if (!on) return;
            static double acc = 0.0; static int n = 0;
            acc += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (++n % 256 == 0) { fprintf(stderr, "set_input_kpool: %.1f us/call (n_pool %u)\n", acc/256, n_pool); acc = 0.0; }
        }
    } timer{ timing, pool_cells ? (uint32_t) pool_cells->ne[0] : 0u, std::chrono::steady_clock::now() };
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    // pool_cells null: affine pools (see kpool_affine_base), the graph derives the cells
    GGML_ASSERT(pool_cells == nullptr || ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(pool_idxs == nullptr || ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = pool_cells ? (uint32_t) pool_cells->ne[0] : kpool_pad(kpool_cur().n_pool_ub, kpool, n_kv);
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub, kpool, n_kv));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    // pool_mask: F16/F32 [n_pool, n_tokens] rows, or I32 [2, n_tokens] visible ranges (qwen4exp decode)
    const bool range_mask = pool_mask->type == GGML_TYPE_I32;
    GGML_ASSERT((range_mask ? pool_mask->ne[0] == 2 : pool_mask->ne[0] == (int64_t) n_pool) && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs == nullptr || (pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool));
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // Sequences present in this ubatch, only their pools are scored.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    pool_end.reserve(n_pool);

    int32_t * pcell = pool_cells ? (int32_t *) pool_cells->data : nullptr;
    int32_t * pidx  = pool_idxs ? (int32_t *) pool_idxs->data : nullptr; // null: contiguous pools, see kpool_contiguous
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // the reps of all pools, the padded new entries must not write them
    const int64_t n_cells = (int64_t) kv_size*n_stream_kv;
    // persistent and all zero between calls: the marks set below are cleared before returning
    std::vector<uint8_t> & is_rep = mem->kpool_cache_is_rep;

    // fast path (unified cache, no member table): the listed pools come from the per-pool
    // arrays of the layout, the new pools from the list kpool_build_state marked, and the padded new entries re-pool
    // into free cells at the end of the cache (a free cell holds no pool, so its pooled slot is never read), which
    // avoids marking every rep. O(n_pool) copies instead of a per-pool loop. LLAMA_KPOOL_FAST_INPUT=0 turns it off
    static const bool fast_env = [] { const char * e = getenv("LLAMA_KPOOL_FAST_INPUT"); return !e || atoi(e) != 0; }();
    const bool fast = fast_env && pidx == nullptr && n_stream_kv == 1; // by_order changes only the mask and the tail

    std::vector<int64_t> pad_free;
    if (fast && n_new_g > n_new) {
        const auto & cells0 = mem->get_mem_idx()->get_cells(0);
        for (int64_t c = (int64_t) kv_size - 1; c >= 0 && pad_free.size() < (size_t) (n_new_g - n_new); --c) {
            if (cells0.is_empty((uint32_t) c)) {
                pad_free.push_back(c);
            }
        }
        if (pad_free.size() < (size_t) (n_new_g - n_new)) {
            pad_free.clear();
        }
    }
    const bool use_rep = n_new_g > n_new && pad_free.empty();
    if (use_rep && is_rep.size() < (size_t) n_cells) {
        is_rep.resize(n_cells, 0);
    }

    uint32_t i_new  = 0;
    uint32_t ip_all = 0;
    if (fast) {
        if (use_rep) {
            for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
                for (const uint32_t rep : lay.seqs[s].pool_rep) {
                    is_rep[rep] = 1;
                }
            }
        }

        // the new pools in layout order (sequence, then pool), as the loop below emits them
        std::vector<uint64_t> news = st.new_list;
        std::sort(news.begin(), news.end());
        for (const uint64_t e : news) {
            const llama_seq_id s  = (llama_seq_id) (e >> 32);
            const uint32_t     pi = (uint32_t) (e & 0xffffffffu);
            const auto &       sq = lay.seqs[s];
            const uint32_t     j  = sq.pools[pi];
            GGML_ASSERT(i_new < n_new);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
            }
            nrep[i_new] = gcell(sq, sq.pool_rep[pi]);
            if (npos != nullptr) {
                const uint32_t c = sq.cells[j].second;
                const auto &   ex = mem->get_mem_idx()->get_cells(s).ext_get(c);
                npos[llama_kpool_pos_idx(0, i_new, n_new_g)] = sq.cells[j].first;
                npos[llama_kpool_pos_idx(1, i_new, n_new_g)] = ex.y;
                npos[llama_kpool_pos_idx(2, i_new, n_new_g)] = ex.x;
                npos[llama_kpool_pos_idx(3, i_new, n_new_g)] = sq.cells[j].first;
            }
            ++i_new;
        }

        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            const auto & sq = lay.seqs[s];
            seq_pool_start[s] = (uint32_t) pool_end.size();
            ip_all += (uint32_t) sq.pools.size();
            if (!seq_in_ub[s] || sq.pools.empty()) {
                continue;
            }
            const uint32_t ip0 = (uint32_t) pool_end.size();
            GGML_ASSERT(ip0 + sq.pools.size() < n_pool);
            for (size_t pi = 0; pcell && pi < sq.pool_rep.size(); ++pi) {
                pcell[ip0 + pi] = (int32_t) sq.pool_rep[pi]; // unified: the global cell is the local one
            }
            pool_end.insert(pool_end.end(), sq.pool_end.begin(), sq.pool_end.end());
        }
    } else
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // The pooled key lives in the last member's row.
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            if (use_rep) {
                is_rep[gcell(sq, rep)] = 1;
            }

            if (st.is_new[ip_all] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
                }
                nrep[i_new] = gcell(sq, rep);
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
                    npos[llama_kpool_pos_idx(0, i_new, n_new_g)] = sq.cells[j].first;
                    npos[llama_kpool_pos_idx(1, i_new, n_new_g)] = e.y;
                    npos[llama_kpool_pos_idx(2, i_new, n_new_g)] = e.x;
                    npos[llama_kpool_pos_idx(3, i_new, n_new_g)] = sq.cells[j].first;
                }
                ++i_new;
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            if (pcell) {
                pcell[ip] = (int32_t) gcell(sq, rep);
            }
            if (pidx) {
                for (uint32_t k = 0; k < kpool; ++k) {
                    pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].second;
                }
            }

            pool_end.push_back(sq.cells[j + kpool - 1].first);
        }
    }
    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(ip_all == st.n_pool_real && pool_end.size() == st.n_pool_ub);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (n_new_g > n_new && !pad_free.empty()) {
        for (uint32_t i = n_new; i < n_new_g; ++i) {
            const int64_t pad_cell = pad_free[i - n_new];
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    } else if (n_new_g > n_new) {
        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
            while (pad_cell < n_cells && is_rep[pad_cell]) {
                ++pad_cell;
            }
            GGML_ASSERT(pad_cell < n_cells);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    }
    // leave the persistent marks all zero for the next call
    if (use_rep) {
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            const auto & sq = lay.seqs[s];
            for (size_t pi = 0; pi < sq.pools.size(); ++pi) {
                is_rep[gcell(sq, sq.cells[sq.pools[pi] + kpool - 1].second)] = 0;
            }
        }
    }

    const uint32_t n_pool_real = (uint32_t) pool_end.size();
    for (uint32_t ip = n_pool_real; (pcell || pidx) && ip < n_pool; ++ip) {
        if (pcell) {
            pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        }
        for (uint32_t k = 0; pidx && k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        T keep{};
        T drop{};
        if constexpr (!std::is_same_v<T, int32_t>) {
            keep = llama_cast<T>(0.0f);
            drop = llama_cast<T>(-INFINITY);
        }

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));

            if constexpr (std::is_same_v<T, int32_t>) {
                data[2*i + 0] = (int32_t) p0;
                data[2*i + 1] = (int32_t) (p0 + nv);
                GGML_UNUSED(keep); GGML_UNUSED(drop);
            } else {
                T * row = data + (size_t) i*n_pool;
                std::fill(row, row + n_pool, drop);
                std::fill(row + p0, row + p0 + nv, keep);
            }

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (range_mask) {
        fill_mask((int32_t *) pool_mask->data);
    } else if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }

    // device pool tables: sync the ubatch's sequences, then one segment per sequence in list order
    if (devtab_desc != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(devtab_desc->buffer) && devtab_desc->type == GGML_TYPE_I32);
        int32_t * d = (int32_t *) devtab_desc->data;
        const int64_t n_seg_max = (devtab_desc->ne[0] - 5)/3;
        int32_t n_seg = 0;
        // LLAMA_KPOOL_DEVTAB_BATCH=1: queue the table uploads of all sequences and wait once per device
        // (ggml_backend_cuda_set_batch), instead of one stream synchronize per upload. Same table contents
        static void (*set_batch)(bool) = [] {
            const char * e = getenv("LLAMA_KPOOL_DEVTAB_BATCH");
            if (!e || atoi(e) == 0) {
                return (void (*)(bool)) nullptr;
            }
            ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
            return reg ? (void (*)(bool)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_batch") : nullptr;
        }();
        if (set_batch) {
            set_batch(true);
        }
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (!seq_in_ub[s]) {
                continue;
            }
            mem->devtab_sync(s);
            GGML_ASSERT(n_seg < n_seg_max);
            d[5 + 3*n_seg + 0] = (int32_t) ((size_t) s*mem->devtab_cap());
            d[5 + 3*n_seg + 1] = (int32_t) lay.seqs[s].pools.size();
            d[5 + 3*n_seg + 2] = (int32_t) seq_pool_start[s];
            ++n_seg;
        }
        if (set_batch) {
            set_batch(false);
        }
        for (int64_t i = 5 + 3*n_seg; i < devtab_desc->ne[0]; ++i) {
            d[i] = 0;
        }
        d[0] = n_seg;
        d[1] = 0;
        d[2] = (int32_t) dummy_cell; // kpool_devtab_pad turns it into the padding of the slot list
        d[3] = 0;
        d[4] = 1;
    }
}
