#!/usr/bin/env python3
# change D, graph side (src/models/qwen4exp.cpp): pool lists of decode-sized ubatches gathered from the device tables
p = '$MODELS_DIR/qwen4/llama-p2p/src/models/qwen4exp.cpp'
s = open(p).read()

def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)

# set_input
rep('''    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos);
        if (compact) {''', '''    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        // device pool tables: pool_slots and pool_idxs are gathered in the graph, the host fills only devtab_desc
        mctx->set_input_kpool(pool_cells, devtab_desc ? nullptr : pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos, devtab_desc);
        if (compact) {''')
rep('''            if (pool_slots != nullptr) {
                const int32_t * cells = (const int32_t *) pool_cells->data;''', '''            if (devtab_desc != nullptr) {
                mctx->kpool_devtab_pad(devtab_desc, n_pad);
            } else if (pool_slots != nullptr) {
                const int32_t * cells = (const int32_t *) pool_cells->data;''')

# can_reuse
rep('''        res &= (pool_idxs == nullptr) == use_rep(mctx, n_group);''', '''        res &= (pool_idxs == nullptr) == use_rep(mctx, n_group);
        {
            const bool dt = use_devtab(mctx, params.ubatch, compact, pool_idxs == nullptr, aff_base);
            res &= (devtab_desc != nullptr) == dt;
            res &= !dt || devtab_desc->ne[0] == 5 + 3*(int64_t) params.ubatch.n_seqs_unq;
        }''')

# use_devtab helper, next to use_rep
rep('''    // length of the cell lists in whole flash attention tiles''', '''    // LLAMA_KPOOL_DEVTAB=1, decode-sized ubatches (< 16 tokens) on the member-table path: pool_slots and pool_idxs come from
    // the persistent device tables (llama_memory_hybrid_idx::devtab_ready) through ggml_internal_kpool_seg_gather, the
    // same lists without the O(n_pool) host fill and upload per graph
    static bool use_devtab(const llama_memory_hybrid_idx_context * mctx, const llama_ubatch & ub, bool compact, bool rep, int64_t aff_base) {
        return compact && !rep && aff_base < 0 && ub.n_tokens < 16 && mctx->kpool_devtab(ub);
    }

    // length of the cell lists in whole flash attention tiles''')

# member
rep('''    ggml_tensor * pool_slots    = nullptr; // I32 [n_pool]         compact pooled keys: the slot of each block's pooled key''', '''    ggml_tensor * pool_slots    = nullptr; // I32 [n_pool]         compact pooled keys: the slot of each block's pooled key
    ggml_tensor * devtab_desc   = nullptr; // I32 [5 + 3*n_seqs]   segments of the device pool tables (see use_devtab)''')

# build_inp_kpool
rep('''    inp->pool_cells = inp->aff_base >= 0 ? nullptr : ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = rep ? nullptr : ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);''', '''    inp->compact    = mctx_hyb->kpool_compact();
    const bool devtab = llm_graph_input_kpool::use_devtab(mctx_hyb, ubatch, inp->compact, rep, inp->aff_base);
    inp->pool_cells = inp->aff_base >= 0 || devtab ? nullptr : ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = rep ? nullptr : devtab ? nullptr : ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    if (devtab) {
        inp->devtab_desc = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 5 + 3*(int64_t) ubatch.n_seqs_unq);
        ggml_set_name(inp->devtab_desc, "kpool_devtab_desc");
        ggml_set_input(inp->devtab_desc);
        auto gather = [&](bool members, int64_t w) {
            ggml_tensor * args[] = { mctx_hyb->kpool_devtab_table(members), inp->devtab_desc };
            ggml_tensor * t = ggml_custom_4d(ctx0, GGML_TYPE_I32, w, n_pool, 1, 1, args, 2, nullptr, GGML_N_TASKS_MAX,
                    const_cast<char *>("ggml_internal_kpool_seg_gather"));
            t->op_params[GGML_INTERNAL_OP_PARAMS + 0] = members ? 1 : 0;
            t->op_params[GGML_INTERNAL_OP_PARAMS + 1] = members ? (int32_t) mctx_idx->get_n_kv() : 0; // the n_kv sentinel row
            return t;
        };
        inp->pool_slots = ggml_reshape_1d(ctx0, gather(false, 1), n_pool);
        inp->pool_idxs  = gather(true, kpool);
        ggml_set_name(inp->pool_slots, "kpool_devtab_slots");
        ggml_set_name(inp->pool_idxs,  "kpool_devtab_members");
    }''')
rep('''    inp->compact = mctx_hyb->kpool_compact();
    if (inp->pool_cells) {''', '''    if (inp->pool_cells) {''')
rep('''    if (inp->pool_idxs) {
        ggml_set_input(inp->pool_idxs);
    }''', '''    if (inp->pool_idxs && !devtab) {
        ggml_set_input(inp->pool_idxs);
    }''')
rep('''    if (inp->pool_idxs) {
        ggml_build_forward_expand(gf, inp->pool_idxs);
    }''', '''    if (inp->pool_idxs && !devtab) {
        ggml_build_forward_expand(gf, inp->pool_idxs);
    }''')
open(p, 'w').write(s)
print('patched')
