#pragma once

#include <cstdint>
#include <cstdlib>

// pools re-pooled per chunk in the qwen4exp graph (LLAMA_KPOOL_NEW_CHUNK=N, off by default; unsloth/llama.cpp#243 uses
// 16384 for glm5-next). Measured on qwen4exp tensor split at 1M: it removes the 512 MiB gather but the compute buffer
// grows (1090 -> 1176 MiB), so it stays opt-in; the new-pool positions are laid out chunk-major so each chunk reads one contiguous view:
// chunk c0..c0+nc holds 4 sections of nc entries at offset 4*c0 (a single chunk is the plain 4 x n layout)
static inline int64_t llama_kpool_new_chunk() {
    static const int64_t v = [] {
        const char * e = getenv("LLAMA_KPOOL_NEW_CHUNK");
        return e && atoll(e) > 0 ? (int64_t) atoll(e) : (int64_t) INT64_MAX/8;
    }();
    return v;
}

static inline int64_t llama_kpool_pos_idx(int64_t k, int64_t i, int64_t n) {
    const int64_t C  = llama_kpool_new_chunk();
    const int64_t c0 = (i / C) * C;
    const int64_t nc = n - c0 < C ? n - c0 : C;
    return 4*c0 + k*nc + (i - c0);
}


#include "llama-memory-hybrid.h"
#include "llama-kpool-diag.h"

#include <array>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <vector>

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus a third cache with one indexer key per token, for block-sparse attention (qwen4exp QSA)
// the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so cell j is one token in both

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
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
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx);

    // Defined out of line because kpool_layout is incomplete here.
    ~llama_memory_hybrid_idx();

    // LLAMA_KPOOL_COMPACT=1 (qwen4exp, unified cache): compact pooled keys. A row of the indexer cache is raw key |
    // pooled key for every cell, but a pooled key is only ever read from the rep cell of a pool, one cell in kpool:
    // at 1M cells that half of the cache is 720 MiB per device with a quarter of it used. Compact, the cache rows keep
    // the raw key only and the pooled keys live in a table of their own with one row per pool slot (180 MiB). A pool
    // takes the slot rep / kpool when it is free, which holds for every pool made of consecutive cells (the affine
    // layouts then stay affine, with a stride of one row), and any free slot otherwise. A slot stays with its rep cell
    // after the pool is dropped until another pool needs it, as the cache row did. The cached state then holds no
    // pooled keys: a restore already re-pools them (mem_idx_stale).
    bool pooled_compact() const { return !pstore.t.empty(); }
    ggml_tensor * get_pooled_storage(int32_t il) const;
    // the slot of the pool whose rep cell this is, -1 when the cell is not the rep of a live pool
    int32_t pslot_get(int64_t cell) const;
    // a slot outside the pool slots for the padding entries of the pool lists, by running number
    int32_t pslot_pad(uint32_t i) const { return (int32_t) (pstore.n_real + i % pooled_store::N_PAD); }
    // every live pool sits in its slot rep / kpool: the affine pool layouts carry over to the table
    bool pslot_all_preferred() const { return pstore.n_nonpref == 0; }

    // LLAMA_KPOOL_SLOT_DIAG (llama-kpool-diag.h): classify the slots of the pools one ubatch scores. news: the new pools as
    // seq << 32 | pool index in layout order, new_slots their slots; pool_slots: the slots of the scored pools (null for
    // affine pools); in_ub: the sequences of the ubatch
    void pslot_diag_ubatch(const std::vector<uint64_t> & news, const int64_t * new_slots, const int32_t * pool_slots,
                           const std::array<uint8_t, LLAMA_MAX_SEQ> & in_ub) const;
    bool pslot_diag_take(llama_seq_id seq_id, llama_kpool_slot_diag & out);

    // LLAMA_KPOOL_DEVTAB=1 (compact pooled keys, one buffer type): persistent per-sequence pool tables on the devices, the
    // slot and the member cells of each pool, rows [s*cap, s*cap + pools) for sequence s. A decode-sized ubatch then
    // gathers its pool lists there (ggml_internal_kpool_seg_gather) instead of the host building and uploading O(n_pool)
    // lists each step: only the pools born since the last sync of a sequence are written. Off after a seq_cp (shared
    // cells can change a live pool's slot without a pop)
    bool          devtab_ready() const { return devtab.slot != nullptr && !devtab.shared; }
    ggml_tensor * devtab_table(bool members) const { return members ? devtab.mem : devtab.slot; }
    uint32_t      devtab_cap()   const { return devtab.cap_seq; }
    uint32_t      devtab_n_seq() const { return devtab.n_seq; }
    // write the rows of sequence s that changed since its last sync
    void          devtab_sync(llama_seq_id s);
    void          devtab_mark_shared() { devtab.shared = true; }
    uint32_t      pslot_n_real() const { return pstore.n_real; }
    static constexpr uint32_t pslot_n_pad() { return pooled_store::N_PAD; }

    // GGML_META_LANE_SEQ (llama_context): called before an edit frees, moves or copies cells of seq_id (-1: of any
    // sequence), so that no graph of that sequence is still running on another lane when another sequence reuses them
    std::function<void(llama_seq_id)> seq_edit_hook;
    // LLAMA_DECODE_PREP (llama-decode-prep.h, llama_context): called first by every public edit, state read or write and
    // seq_pos query, so that a prepared decode is dropped before anything sees or changes its cells
    std::function<void()> prep_hook;
    // LLAMA_DECODE_PREP: a dropped prepared decode re-pools sequence s from p0 on (as a rejected draft does)
    void prep_stale(llama_seq_id s, llama_pos p0) { mem_idx_stale_set(s, p0); }
    // some cells or pools are shared by sequences (seq_cp, or tokens of several sequences)
    bool seq_shared() const { return devtab.shared; }

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid_idx specific API
    //

    llama_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    // The model's indexer pool size.
    uint32_t get_kpool() const { return hparams_idx.indexer_kpool; }

    // Whether pools are kpool consecutive cells in sequence order (qwen4exp) instead of kpool consecutive positions.
    bool get_kpool_by_order() const { return hparams_idx.indexer_kpool_by_order; }

    // Which cells of a sequence make up which pool of kpool consecutive positions (or cells, in order mode).
    // It is kept here because it outlives the batch: pools are fixed by the positions relative to the
    // sequence's first one, so a ubatch only ever appends to it. A sequence edit drops it from the stale
    // position on, or all of it for an edit at or before the first position, see mem_idx_stale.
    struct kpool_layout;

    const kpool_layout & kpool_layout_update();
    const kpool_layout & kpool_layout_get() const;
    bool kpool_layout_ready() const { return kpool_lay != nullptr; }

    // The pooled keys persist in the idx cache across batches. A sequence edit can regroup the pools
    // from some position on, which stales every pooled key at or after it. POS_CLEAN means none.
    using stale_pos_t = std::array<llama_pos, LLAMA_MAX_SEQ>;

    static constexpr llama_pos POS_CLEAN = std::numeric_limits<llama_pos>::max();

    static stale_pos_t stale_pos_clean() {
        stale_pos_t res;
        res.fill(POS_CLEAN);
        return res;
    }

    const stale_pos_t & mem_idx_stale_get() const { return mem_idx_stale; }

    // per-decode k-pool scratch kept across decodes (a decode builds a new context, and re-allocating the per-cell
    // vectors, 4 MiB + 1 MiB at 1M cells, cost ~0.2 ms of page faults per decode, 3 decodes per MTP step)
    std::vector<uint32_t> kpool_cache_is_new;
    std::vector<uint32_t> kpool_cache_rep_gen;
    uint32_t              kpool_cache_gen = 0;
    std::vector<uint8_t>  kpool_cache_is_rep;
    void mem_idx_stale_clear() { mem_idx_stale.fill(POS_CLEAN); }

private:
    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(llama_seq_id seq_id);

    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // llama_kv_cache keeps a reference to what it is given
    llama_hparams hparams_idx;

    const std::unique_ptr<llama_kv_cache> mem_idx;

    // unique_ptr because kpool_layout is incomplete here
    std::unique_ptr<kpool_layout> kpool_lay;

    // seq_id < 0 stales every sequence, p0 < 0 stales the sequence from its first position
    void mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0);

    // the position an edit at p0 stales the sequence from
    llama_pos mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const;

    stale_pos_t mem_idx_stale = stale_pos_clean();

    // see pooled_compact
    struct pooled_store {
        static constexpr uint32_t N_PAD = 8192;
        std::vector<ggml_context_ptr>        ctxs;
        std::vector<ggml_backend_buffer_ptr> bufs;
        std::map<int32_t, ggml_tensor *>     t;        // per indexer layer, [head_size, n_real + N_PAD] in the cache type
        std::vector<int32_t> owner;                    // [n_real] rep cell of the slot, -1 when it was never used
        std::vector<uint16_t> nref;                    // [n_real] live pools over the owner cell, 0 once they were all dropped
        std::vector<int32_t> slot_of;                  // [n_cells] slot of the rep cell, -1 when it has none
        uint32_t n_real    = 0;
        uint32_t n_nonpref = 0;                        // live pools outside their slot rep / kpool
        uint32_t cursor    = 0;
    } pstore;

    void pooled_init(const llama_model & model, bool no_alloc, ggml_type type_k, uint32_t kv_size);

    // see devtab_ready
    struct pool_devtab {
        std::vector<ggml_context_ptr>        ctxs;
        std::vector<ggml_backend_buffer_ptr> bufs;
        ggml_tensor * slot = nullptr; // I32 [1, n_seq*cap]
        ggml_tensor * mem  = nullptr; // I32 [kpool, n_seq*cap]
        uint32_t cap_seq = 0;
        uint32_t n_seq   = 0;
        bool     shared  = false;
        std::array<uint32_t, LLAMA_MAX_SEQ> n_synced  = {};
        std::array<uint64_t, LLAMA_MAX_SEQ> ver_synced = {};
        // one staging buffer per sequence: with LLAMA_KPOOL_DEVTAB_BATCH the uploads of all sequences are queued before
        // the single wait, so no buffer may be reused before it
        std::array<std::vector<int32_t>, LLAMA_MAX_SEQ> stage;
    } devtab;
    // birth number of the next pushed pool (kpool_layout::seq::pool_birth), never reset
    uint64_t pool_birth_ctr = 0;
    // false: no free slot now (the update pops of higher sequences are still to come), see kpool_layout_update
    bool pslot_acquire(uint32_t rep);
    std::vector<uint32_t> pslot_pending; // reps of pools pushed without a slot, acquired at the end of kpool_layout_update
    void pslot_release(uint32_t rep);
    // the slot holds the pooled key of a live pool
    bool pslot_live(int32_t s) const { return pstore.nref[s] > 0; }

    // see pslot_diag_ubatch
    mutable std::array<llama_kpool_slot_diag, LLAMA_MAX_SEQ> pdiag {};
    mutable std::vector<uint32_t> pdiag_stamp;
    mutable uint32_t              pdiag_gen = 0;
};

// LLAMA_KPOOL_COMPACT, see llama_memory_hybrid_idx::pooled_compact
static inline bool llama_kpool_compact() {
    static const bool on = [] { const char * e = getenv("LLAMA_KPOOL_COMPACT"); return e && atoi(e) != 0; }();
    return on;
}

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    class kpool_access {
    public:
        ggml_tensor * gather_key_gate(ggml_tensor * idxs) const;
        ggml_tensor * scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const;
        ggml_tensor * gather_pooled(ggml_tensor * idxs) const;
        // the pooled-key part of every cache row, [n_embd, n_cells] in the cache type (rows strided by the full row)
        ggml_tensor * pooled_rows() const { return pooled; }

    private:
        friend class llama_memory_hybrid_idx_context;

        // pooled_table: the compact pooled keys (llama_memory_hybrid_idx::pooled_compact), the cache rows then hold
        // the per-token part only and the pooled accessors take slots instead of cells
        kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd, ggml_tensor * pooled_table = nullptr);

        ggml_context * ctx;
        ggml_tensor  * key_gate;
        ggml_tensor  * pooled;
    };

    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_idx_context(); // Defined out of line because kpool_state is incomplete here.

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer
    const llama_kv_cache_context * get_idx() const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    // glm5-next and qwen4exp, complete pools of kpool cells per sequence, scored as whole pools.
    uint32_t get_n_kpool    () const; // Padded pool count, where the last pool is always unused.
    uint32_t get_n_kpool_new() const; // Pools to re-pool this ubatch, padded to a stable bound, never below 1.
    kpool_access get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd) const;

    // every pool is made of consecutive cells (unified cache): graphs may pass the rep cells only (ggml_top_k_rows_rep)
    bool kpool_contiguous() const;

    // compact pooled keys (llama_memory_hybrid_idx::pooled_compact): the pooled accessors of get_kpool_access take the
    // slot of a pool instead of its rep cell. kpool_slot translates a cell; a cell that is no rep (the padding of the
    // pool lists) gets the next padding slot
    bool    kpool_compact() const;
    int32_t kpool_slot(int64_t cell, uint32_t & n_pad) const;
    // LLAMA_KPOOL_SLOT_DIAG: count the bad slots of this ubatch, after the caller translated the new reps (new_slots, first
    // n_new entries) and the scored pools (pool_slots, null for affine pools) to slots
    void kpool_slot_diag(const int64_t * new_slots, const int32_t * pool_slots, const llama_ubatch * ubatch) const;

    // see the definition: the base cell of an affine pool layout for this ubatch, -1 when there is none
    int64_t kpool_affine_base(const llama_ubatch & ub, uint32_t n_pool) const;

    // the pool lists of this ubatch can come from the device tables (llama_memory_hybrid_idx::devtab_ready)
    bool          kpool_devtab(const llama_ubatch & ub) const;
    ggml_tensor * kpool_devtab_table(bool members) const;
    // desc of the gathered lists: set_input_kpool writes the segments and leaves the dummy cell in desc[2], this sets the
    // padding of the slot list (desc[1..4]) as kpool_slot would give it after n_pad padding slots
    void          kpool_devtab_pad(ggml_tensor * desc, uint32_t n_pad) const;
    // sel_mask (F32 [n_sel, 1, 1, n_tokens], can be null): 0 for the live selection slots, -inf for the dead ones
    // new_pool_pos (I32 [4*n_new]): M-RoPE position of each new pool's first member, for pooled keys rotated at pooling time
    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                         const llama_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr, ggml_tensor * devtab_desc = nullptr) const;

    // LLAMA_DECODE_PREP (llama-decode-prep.h): undo of the host state that apply() changes for the current ubatch
    // the batch is one ubatch and every cell it takes is free now (apply then only fills free cells, no purge)
    bool prep_supported() const;
    struct prep_snapshot;
    // call before apply(): the cells the ubatch takes and the heads of both caches, the recurrent cells
    std::shared_ptr<prep_snapshot> prep_save() const;
    // after apply(): put the saved state back, the pool layout re-pools each sequence from its first ubatch position
    void prep_restore(const prep_snapshot & snap);
    // after the token ids of the ubatch changed: the token id kept in each cell (llama_kv_cell_ext::tok)
    void prep_set_tokens(const llama_ubatch & ub);

private:
    llama_memory_hybrid_idx * mem = nullptr;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // the indexer cells of each ubatch, kept for pools in cache order (qwen4exp): token s*n + i of ubatch u
    // sits in cell idxs[s][i] of stream strm[s] of sinfos_kpool[u], and several cells can share a position
    const slot_info_vec_t sinfos_kpool;

    // null unless the model has an indexer
    const llama_memory_context_ptr ctx_idx;

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;

    // Which pools of the layout this ubatch must re-pool. The layout itself belongs to the memory.
    struct kpool_state;
    kpool_state kpool_build_sizes() const;
    void kpool_build_state(const llama_ubatch & ubatch);
    const kpool_state & kpool_cur() const;

    // unique_ptr because kpool_state is incomplete here.
    std::unique_ptr<kpool_state> kpool_st;

    // The ubatch kpool_st was built for, guards against reads before apply.
    size_t i_kpool = SIZE_MAX;

    // Whether this context tracks k-pool states.
    bool kpool_track() const;

    // Positions each sequence must re-pool from, cleared only after the first ubatch succeeds
    llama_memory_hybrid_idx::stale_pos_t mem_idx_stale_batch = llama_memory_hybrid_idx::stale_pos_clean();
};
