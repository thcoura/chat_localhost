#include "models.h"

extern thread_local bool llm_conv_allow_view;
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include "llama-qsa-split.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>

// LLAMA_DEBUG_SUM=1 (debug): a CPU op prints a hash of the tensor every time the graph runs, to find where two
// configurations first diverge (ggml_internal_debug_sum)
static void qwen4exp_debug_sum(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * t, const char * name, int il) {
    static const bool on = [] { const char * e = getenv("LLAMA_DEBUG_SUM"); return e && atoi(e) != 0; }();
    if (!on || t == nullptr) {
        return;
    }
    ggml_tensor * args[] = { ggml_is_contiguous(t) ? t : ggml_cont(ctx, t) };
    ggml_tensor * d = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 1, nullptr, 1, const_cast<char *>("ggml_internal_debug_sum"));
    ggml_format_name(d, "%s-%d", name, il);
    ggml_build_forward_expand(gf, d);
}


// LLAMA_MTP_DRAFT_PREFIX=N: the MTP draft head covers token ids [0, N) and the control tokens after the last normal one
// (0: the full head). Ignored when N leaves no gap
static int64_t qwen4exp_mtp_draft_tail(const llama_model & model) {
    const auto & vocab = model.vocab;
    int64_t t0 = vocab.n_tokens();
    while (t0 > 0 && !vocab.is_normal((llama_token) (t0 - 1))) {
        t0--;
    }
    return t0;
}

static int64_t qwen4exp_mtp_draft_prefix(const llama_model & model) {
    static const int64_t n = [] { const char * e = getenv("LLAMA_MTP_DRAFT_PREFIX"); return e ? (int64_t) atoll(e) : (int64_t) 0; }();
    if (n <= 0 || model.output == nullptr || n >= qwen4exp_mtp_draft_tail(model)) {
        return 0;
    }
    return n;
}

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // RMS per hc stream of the trunk residual, so the gammas load as [n_embd, hc] like the mixer norms
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    for (int il = 0; il < n_layer; ++il) {
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);
        qwen4exp_debug_sum(ctx0, gf, res_hc, "dbg_attn", il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
        qwen4exp_debug_sum(ctx0, gf, res_hc, "dbg_ffn", il);
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_out());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * h_norm = build_norm(ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens), layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e_norm, h_norm, 0)); // [n_embd, hc, n_tokens]
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (const int64_t n_pre = qwen4exp_mtp_draft_prefix(model); n_pre > 0) {
        // draft head over a prefix of the vocabulary (byte-level BPE ids follow the merge order, the frequent pieces
        // first), the control tokens at the end and, with LLAMA_MTP_DRAFT_VOCAB, the listed tokens past the prefix (the
        // extension of the vocabulary holds most non-English pieces): views of the output rows plus a small copy. The
        // draft only proposes, the full head verifies, so the output does not change (FR-Spec, arXiv 2502.14856)
        const int64_t n_full = model.output->ne[1];
        const int64_t t0     = qwen4exp_mtp_draft_tail(model);
        const int64_t n_out  = cur->ne[1];
        ggml_tensor * w      = model.output;
        ggml_tensor * head   = build_lora_mm(ggml_view_2d(ctx0, w, w->ne[0], n_pre, w->nb[1], 0), cur);
        ggml_tensor * tail   = build_lora_mm(ggml_view_2d(ctx0, w, w->ne[0], n_full - t0, w->nb[1], t0*w->nb[1]), cur);
        ggml_tensor * gap    = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, t0 - n_pre, n_out), -INFINITY);
        ggml_tensor * mtp_x  = cur;
        cur = ggml_concat(ctx0, ggml_concat(ctx0, head, gap, 0), tail, 0);
        if (model.output_dft) {
            const int64_t K     = model.output_dft->ne[1];
            ggml_tensor * small = build_lora_mm(model.output_dft, mtp_x); // [K, n_out]
            cur = ggml_set_rows(ctx0, ggml_reshape_3d(ctx0, cur, 1, n_full, n_out), ggml_reshape_3d(ctx0, small, 1, K, n_out),
                    ggml_reshape_3d(ctx0, model.output_dft_ids, K, 1, 1));
            cur = ggml_reshape_2d(ctx0, cur, n_full, n_out);
        }
    } else if (model.output_dft) {
        // reduced draft head (LLAMA_MTP_DRAFT_VOCAB): logits of the listed tokens, -inf elsewhere
        const int64_t K      = model.output_dft->ne[1];
        const int64_t n_out  = cur->ne[1];
        const int64_t n_full = model.output->ne[1];
        ggml_tensor * small  = build_lora_mm(model.output_dft, cur); // [K, n_out]
        ggml_tensor * full   = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_full, n_out), -INFINITY);
        cur = ggml_set_rows(ctx0, full, ggml_reshape_3d(ctx0, small, 1, K, n_out),
                ggml_reshape_3d(ctx0, model.output_dft_ids, K, 1, 1));
        cur = ggml_reshape_2d(ctx0, cur, n_full, n_out);
    } else {
        cur = build_lora_mm(model.output, cur);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// LLAMA_QSA_INDEXER_DIRECT=N: the indexer reads the pooled keys in place up to N tokens (default 8, 0 = off)
static int64_t qwen4exp_qsa_direct_max() {
    static const int64_t v = [] { const char * e = getenv("LLAMA_QSA_INDEXER_DIRECT"); return e ? (int64_t) atoll(e) : (int64_t) 8; }();
    return v;
}

// decode and drafts (<= 2 tokens) with the in-place indexer read and 4 indexer heads: the pool mask is the range [lo, hi)
// of pools each token sees, I32 [2, n_tokens], in place of the F16 [n_pool, n_tokens] rows (1 MB per graph at 1M, uploaded
// through the x4 link of the second GPU). LLAMA_KPOOL_RANGE_MASK=0 turns it off
// the prompt indexer reads the pooled keys in place too (4 heads): default on, the CUDA int8 tensor-core kernel reads the
// q4_0 cache rows (with the f32 copy the tile kernel was 0.3-0.6 % faster), LLAMA_QSA_INDEXER_DIRECT_PROMPT=0 restores the copy
static bool qwen4exp_qsa_direct_prompt() {
    static const bool v = [] { const char * e = getenv("LLAMA_QSA_INDEXER_DIRECT_PROMPT"); return !e || atoi(e) != 0; }();
    return v;
}

// prompts with the in-place read too (LLAMA_KPOOL_RANGE_MASK_PROMPT=0 keeps the F16 rows): at 1M the rows are ~115 MB per
// ubatch, filled on the host and uploaded to each GPU, which serialized the pipeline
static bool qwen4exp_kpool_range_mask(const llama_hparams & hp, const llama_model & model, uint32_t n_tokens) {
    static const bool on        = [] { const char * e = getenv("LLAMA_KPOOL_RANGE_MASK"); return !e || atoi(e) != 0; }();
    static const bool on_prompt = [] { const char * e = getenv("LLAMA_KPOOL_RANGE_MASK_PROMPT"); return !e || atoi(e) != 0; }();
    // split mode tensor: the indexer is mirrored (meta handle_lightning_indexer), its inputs too
    if (!on || hp.indexer_n_head != 4 || qwen4exp_qsa_direct_max() <= 0) {
        return false;
    }
    if (n_tokens <= 2 && (int64_t) n_tokens <= qwen4exp_qsa_direct_max()) {
        return true;
    }
    // LLAMA_KPOOL_RANGE_MASK_MULTI=1: 3-15 tokens (decode of several sequences) take the ranges too. The CUDA kernels
    // then score each token only against its own sequence's pools, with the arithmetic of the F16 path (same scores),
    // and the host neither fills nor uploads the [n_pool, n_tokens] rows
    static const bool on_multi = [] { const char * e = getenv("LLAMA_KPOOL_RANGE_MASK_MULTI"); return e && atoi(e) != 0; }();
    if (on_multi && n_tokens > 2 && n_tokens < 16 && ((int64_t) n_tokens <= qwen4exp_qsa_direct_max() || qwen4exp_qsa_direct_prompt())) {
        return true;
    }
    // the prompt reads in place only with the direct prompt read (the gathered copy takes F16 rows)
    // (16+ tokens: the CUDA tile kernels read the ranges, the vector kernel of smaller batches reads rows)
    return on_prompt && n_tokens >= 16 && (int64_t) n_tokens > qwen4exp_qsa_direct_max() && qwen4exp_qsa_direct_prompt();
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        // device pool tables: pool_slots and pool_idxs are gathered in the graph, the host fills only devtab_desc
        mctx->set_input_kpool(pool_cells, devtab_desc ? nullptr : pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos, devtab_desc);
        if (compact) {
            // compact pooled keys: the pooled accessors take the slot of a pool, the memory filled in rep cells
            uint32_t n_pad = 0;
            int64_t * nrep = (int64_t *) new_pool_rep->data;
            for (int64_t i = 0; i < new_pool_rep->ne[0]; ++i) {
                nrep[i] = mctx->kpool_slot(nrep[i], n_pad);
            }
            if (devtab_desc != nullptr) {
                mctx->kpool_devtab_pad(devtab_desc, n_pad);
            } else if (pool_slots != nullptr) {
                const int32_t * cells = (const int32_t *) pool_cells->data;
                int32_t * slots = (int32_t *) pool_slots->data;
                for (uint32_t p = 0; p < n_pool; ++p) {
                    slots[p] = mctx->kpool_slot(cells[p], n_pad);
                }
            }
            if (llama_kpool_slot_diag_on()) {
                mctx->kpool_slot_diag(nrep, pool_slots != nullptr && devtab_desc == nullptr ? (const int32_t *) pool_slots->data : nullptr, ubatch);
            }
        }
        if (split_cells != nullptr) {
            set_input_split();
        }
    }

    // the row of each pool's pooled key for the pooled accessors: its slot (compact pooled keys) or its rep cell
    ggml_tensor * pooled_idx() const { return compact ? pool_slots : pool_cells; }

    // split scoring: the lists hold device 0's pools and then device 1's (llama-qsa-split.h: by default the pools of
    // even index and the odd ones)
    void set_input_split() {
        const int32_t * cells = (const int32_t *) pooled_idx()->data; // the split lists only address the pooled keys
        int32_t * s_cells = (int32_t *) split_cells->data;
        int32_t * s_ids   = (int32_t *) split_ids->data;
        // device 0's pools first, then device 1's, each in ascending pool order (the tie rule of the top-k relies on it)
        uint32_t i0 = 0;
        uint32_t i1 = llama_qsa_split_count0(n_pool);
        for (uint32_t p = 0; p < n_pool; ++p) {
            uint32_t & i = llama_qsa_split_dev(p) == 0 ? i0 : i1;
            s_cells[i] = cells[p];
            s_ids[i]   = (int32_t) p;
            ++i;
        }
        int32_t * slot = (int32_t *) split_slot->data;
        slot[0] = 0;
        slot[1] = 1;

        // a range [lo, hi) of pools is the range [count0(lo), count0(hi)) of device 0's pools and
        // [lo - count0(lo), hi - count0(hi)) of device 1's
        const int32_t * range = (const int32_t *) pool_mask->data; // [2, n_tokens]
        for (size_t c = 0; c < split_masks.size(); ++c) {
            int32_t * m = (int32_t *) split_masks[c]->data; // [4, nt]
            const int64_t nt = split_masks[c]->ne[1];
            for (int64_t i = 0; i < nt; ++i) {
                const int32_t lo  = range[2*(split_t0[c] + i) + 0];
                const int32_t hi  = range[2*(split_t0[c] + i) + 1];
                const int32_t lo0 = (int32_t) llama_qsa_split_count0((uint32_t) lo);
                const int32_t hi0 = (int32_t) llama_qsa_split_count0((uint32_t) hi);
                m[4*i + 0] = lo0;
                m[4*i + 1] = hi0;
                m[4*i + 2] = lo - lo0;
                m[4*i + 3] = hi - hi0;
            }
        }
    }

    // the range mask of the tokens [t0, t0 + nt) for the split scoring, one input per chunk of the selection (the
    // QSA layers share them: the chunks come in the same order in every layer)
    ggml_tensor * split_mask(ggml_context * ctx, size_t c, int64_t t0, int64_t nt) {
        if (c < split_masks.size()) {
            GGML_ASSERT(split_t0[c] == t0 && split_masks[c]->ne[1] == nt);
            return split_masks[c];
        }
        GGML_ASSERT(c == split_masks.size());
        ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, nt);
        ggml_format_name(m, "kpool_split_mask_%d", (int) c);
        ggml_set_input(m);
        split_masks.push_back(m);
        split_t0.push_back(t0);
        return m;
    }

    // LLAMA_QSA_SPLIT_INDEXER=1, tensor split over two devices: each device scores half of the pools and ranks them,
    // the candidates are exchanged (an exact all-reduce) and merged, instead of both devices scoring and ranking
    // every pool. The result is the same set of pools (ggml_internal_topk_merge keeps the tie rule of ggml_top_k)
    static bool use_split(const llama_model & model, uint32_t n_pool, uint32_t kpool, bool range_mask, int64_t aff_base,
            uint32_t n_tokens, uint32_t n_group) {
        static const bool on = [] { const char * e = getenv("LLAMA_QSA_SPLIT_INDEXER"); return e && atoi(e) != 0; }();
        // LLAMA_QSA_SPLIT_MIN_POOLS: the split pays once the context is long enough for the scoring to outweigh the
        // exchange of the candidates. Measured with 3 lanes and one exchange per layer: break-even near 100K tokens
        // (25K pools), +5 % at 450K, +12 % at 950K. Default 32768 pools.
        static const uint32_t min_pools = [] { const char * e = getenv("LLAMA_QSA_SPLIT_MIN_POOLS"); return e ? (uint32_t) atoll(e) : 32768u; }();
        const uint32_t n_top = std::min<uint32_t>(n_pool, model.hparams.indexer_top_k / kpool);
        return on && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && model.get_split_state_ud.n_devices == 2 &&
            range_mask && aff_base < 0 && n_tokens >= 16 && n_group > 0 && n_pool >= min_pools &&
            std::min(llama_qsa_split_count0(n_pool), n_pool - llama_qsa_split_count0(n_pool)) >= n_top &&
            2*n_top <= 4096 && n_pool < (1u << 24);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= n_pool == mctx->get_n_kpool();
        // the affine view offset is part of the graph
        res &= aff_base == affine_base(mctx, params.ubatch, n_pool, pool_idxs == nullptr, range_mask && params.ubatch.n_tokens <= 2);
        res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
        res &= (pool_mask->type == GGML_TYPE_I32) == range_mask;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();
        res &= n_group           == sel_group(params.cparams, params.ubatch);
        res &= (pool_idxs == nullptr) == use_rep(mctx, n_group);
        {
            const bool dt = use_devtab(mctx, params.ubatch, compact, pool_idxs == nullptr, aff_base);
            res &= (devtab_desc != nullptr) == dt;
            res &= !dt || devtab_desc->ne[0] == 5 + 3*(int64_t) params.ubatch.n_seqs_unq;
        }
        res &= (split_cells != nullptr) == use_split(*split_model, n_pool, kpool, range_mask, aff_base, params.ubatch.n_tokens, n_group);

        static const bool dbg = getenv("LLAMA_GRAPH_REUSE_WHY") != nullptr;
        if (dbg && !res) {
            LLAMA_LOG_WARN("REUSE_FAIL kpool: n_pool %u/%u n_kv %lld/%u n_new %u/%u n_group %d/%d aff %lld\n", n_pool, mctx->get_n_kpool(),
                (long long) n_kv, idx->get_n_kv(), n_new, mctx->get_n_kpool_new(), (int) n_group, (int) sel_group(params.cparams, params.ubatch), (long long) aff_base);
        }

        return res;
    }

    static int64_t affine_base(const llama_memory_hybrid_idx_context * mctx, const llama_ubatch & ub, uint32_t n_pool, bool rep, bool range) {
        static const bool on = [] { const char * e = getenv("LLAMA_KPOOL_AFFINE"); return !e || atoi(e) != 0; }();
        return on && rep && range ? mctx->kpool_affine_base(ub, n_pool) : -1;
    }

    // contiguous pools on the row-list path: the graph takes the rep cells only (ggml_top_k_rows_rep), pool_idxs
    // ([kpool, n_pool] I32, 3.9 MB per graph at 1M) is neither built nor uploaded. LLAMA_KPOOL_REP=0 turns it off
    static bool use_rep(const llama_memory_hybrid_idx_context * mctx, uint32_t n_group) {
        static const bool on = [] { const char * e = getenv("LLAMA_KPOOL_REP"); return !e || atoi(e) != 0; }();
        return on && n_group > 0 && mctx->kpool_contiguous();
    }

    // LLAMA_KPOOL_DEVTAB=1, decode-sized ubatches (< 16 tokens) on the member-table path: pool_slots and pool_idxs come from
    // the persistent device tables (llama_memory_hybrid_idx::devtab_ready) through ggml_internal_kpool_seg_gather, the
    // same lists without the O(n_pool) host fill and upload per graph
    static bool use_devtab(const llama_memory_hybrid_idx_context * mctx, const llama_ubatch & ub, bool compact, bool rep, int64_t aff_base) {
        return compact && !rep && aff_base < 0 && ub.n_tokens < 16 && mctx->kpool_devtab(ub);
    }

    // length of the cell lists in whole flash attention tiles: n_group times one token's selection, which bounds the
    // union of the group's picked blocks plus each token's own tail. a list then takes the same bytes at every group
    // size, so the prompt-size reserve graph covers them all
    static uint32_t n_sel_rows(uint32_t n_sel, uint32_t n_group) {
        return n_group*GGML_PAD(n_sel, 256);
    }

    // tokens per cell list, 0 for the n_kv-wide mask: flash attention reads only the listed rows, so the other
    // sequences of a unified cache cost nothing
    // with few tokens per sequence (decode, drafts) each token has its own list, a prompt shares one list per 8 tokens,
    // the query tile of the flash attention kernels
    // every graph takes the lists, at any cache size: a graph of another shape replaces the reserved allocation, and
    // the growing graphs of a prompt then re-plan it at every ubatch
    static uint32_t sel_group(const llama_cparams & cparams, const llama_ubatch & ubatch) {
        if (!cparams.flash_attn || !cparams.fused_kv_rows || !cparams.fused_top_k_mask) {
            return 0;
        }
        return ubatch.n_tokens <= 8*ubatch.n_seqs_unq && ubatch.n_tokens <= 64 ? 1 : 8;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_slots    = nullptr; // I32 [n_pool]         compact pooled keys: the slot of each block's pooled key
    ggml_tensor * devtab_desc   = nullptr; // I32 [5 + 3*n_seqs]   segments of the device pool tables (see use_devtab)
    bool          compact       = false;   // llama_memory_hybrid_idx::pooled_compact
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member
    // split scoring (see use_split), null / empty when off
    ggml_tensor * split_cells   = nullptr; // I32 [n_pool]         pool_cells, device 0's pools then device 1's
    ggml_tensor * split_ids     = nullptr; // I32 [n_pool]         the pool index of each entry of split_cells
    ggml_tensor * split_slot    = nullptr; // I32 [2]              0, 1: the block of the candidates of each device
    std::vector<ggml_tensor *> split_masks; // I32 [4, nt]         per chunk: [lo, hi) of the even and of the odd pools
    std::vector<int64_t>       split_t0;    // first token of each chunk
    const llama_model *        split_model = nullptr;

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
    uint32_t n_group = 0; // see sel_group
    bool range_mask = false; // see qwen4exp_kpool_range_mask, fixed per graph shape (n_tokens)
    uint32_t n_pool = 0;
    // >= 0: affine pools (the ubatch's sequence holds consecutive cells from aff_base), no pool_cells input: the indexer
    // reads a view of every kpool-th cache row and the row lists follow from the base (LLAMA_KPOOL_AFFINE=0 turns it off)
    int64_t aff_base = -1;
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);

    const bool rep = llm_graph_input_kpool::use_rep(mctx_hyb, llm_graph_input_kpool::sel_group(cparams, ubatch));

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->n_pool     = n_pool;
    inp->range_mask = qwen4exp_kpool_range_mask(hparams, model, n_tokens);
    inp->aff_base   = llm_graph_input_kpool::affine_base(mctx_hyb, ubatch, n_pool, rep, inp->range_mask && n_tokens <= 2);
    inp->compact    = mctx_hyb->kpool_compact();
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
    }
    inp->pool_mask  = inp->range_mask ? ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 2, n_tokens) :
                                        ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    if (inp->pool_cells) {
        ggml_set_input(inp->pool_cells);
        if (inp->compact) {
            inp->pool_slots = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
            ggml_set_input(inp->pool_slots);
            ggml_build_forward_expand(gf, inp->pool_slots);
        }
    }
    if (inp->pool_idxs && !devtab) {
        ggml_set_input(inp->pool_idxs);
    }
    ggml_set_input(inp->pool_mask);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    if (inp->pool_cells) {
        ggml_build_forward_expand(gf, inp->pool_cells);
    }
    if (inp->pool_idxs && !devtab) {
        ggml_build_forward_expand(gf, inp->pool_idxs);
    }
    ggml_build_forward_expand(gf, inp->pool_mask);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    inp->split_model = &model;
    if (llm_graph_input_kpool::use_split(model, n_pool, kpool, inp->range_mask, inp->aff_base, n_tokens,
                llm_graph_input_kpool::sel_group(cparams, ubatch))) {
        inp->split_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
        inp->split_ids   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
        inp->split_slot  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 2);
        ggml_set_name(inp->split_cells, "kpool_split_cells");
        ggml_set_name(inp->split_ids,   "kpool_split_ids");
        ggml_set_name(inp->split_slot,  "kpool_split_slot");
        ggml_set_input(inp->split_cells);
        ggml_set_input(inp->split_ids);
        ggml_set_input(inp->split_slot);
    }

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;
    inp->n_group = llm_graph_input_kpool::sel_group(cparams, ubatch);

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor **                          sel_rows,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->n_pool;
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    // (compact pooled keys: the row is the raw key alone, the pooled keys have their own table)
    ggml_tensor * packed = nullptr;
    if (inp_kpool->compact) {
        packed = ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens);
    } else {
        ggml_tensor * pzero = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
        packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    }
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // pool only the blocks this ubatch completes or regroups
    // a regroup (and the full-context reserve) re-pools every pool: the f32 gather of the raw member keys is then
    // [idx_dim, kpool*n_pool] (512 MiB per layer at 1M), so LLAMA_KPOOL_NEW_CHUNK=N pools in chunks of N pools
    // (opt-in, see llama_kpool_new_chunk; unsloth/llama.cpp#243 does it for glm5-next); each chunk ends in its scatter, so only one chunk is alive.
    // A normal ubatch re-pools ~n_tokens/kpool pools and keeps the single-chunk graph unchanged.
    const int64_t n_new_chunk = llama_kpool_new_chunk();
    for (int64_t c0 = 0; c0 < n_new; c0 += n_new_chunk) {
        const int64_t nc = std::min(n_new_chunk, n_new - c0);
        const bool whole = nc == n_new;

        ggml_tensor * idxs = whole ? inp_kpool->new_pool_flat :
            ggml_view_1d(ctx0, inp_kpool->new_pool_flat, kpool*nc, c0*kpool*ggml_element_size(inp_kpool->new_pool_flat));
        ggml_tensor * rep  = whole ? inp_kpool->new_pool_rep :
            ggml_view_1d(ctx0, inp_kpool->new_pool_rep, nc, c0*ggml_element_size(inp_kpool->new_pool_rep));
        // positions are chunk-major (llama_kpool_pos_idx): the chunk's 4 sections are one contiguous view
        ggml_tensor * pos  = whole ? inp_kpool->new_pool_pos :
            ggml_view_1d(ctx0, inp_kpool->new_pool_pos, 4*nc, 4*c0*ggml_element_size(inp_kpool->new_pool_pos));

        ggml_tensor * rows = kpool_cache.gather_key_gate(idxs);
        rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, nc);

        // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
        ggml_tensor * pooled_new = nullptr;
        for (int64_t i = 0; i < kpool; ++i) {
            ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, nc, rows->nb[2], i*rows->nb[1]);
            pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
        }
        pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
        pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

        pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, nc);
        pooled_new = build_rope(pooled_new, pos, il);
        pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, nc);
        cb(pooled_new, "indexer_pool_k_new", il);

        // scatter the fresh pooled keys into their rep rows, then gather all n_pool of them by cell:
        // the older pools come from the rows earlier ubatches wrote
        ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, rep));
    }
    // decode and drafts: the indexer reads the pooled keys from their cache rows through pool_cells, the prompt
    // gathers them into one f32 copy for the tiled kernel ([idx_dim, n_pool] f32 per layer and per call: at 300K the
    // decode copy alone was ~1 ms per step). LLAMA_QSA_INDEXER_DIRECT=N: direct read up to N tokens (default 8, 0 = off)
    // the prompt reads them in place too when the indexer has 4 heads (the CUDA tile kernel reads through the rows)
    const int64_t direct_max = qwen4exp_qsa_direct_max();
    const bool direct_prompt = qwen4exp_qsa_direct_prompt();
    // also with split mode tensor: the indexer and the pooled-key cache are mirrored
    const bool idx_direct = n_tokens <= direct_max || (direct_prompt && direct_max > 0 && n_idx_h == 4);

    ggml_tensor * pooled = nullptr;
    if (!idx_direct) {
        pooled = kpool_cache.gather_pooled(inp_kpool->pooled_idx());
        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
        cb(pooled, "indexer_k", il);
    }

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);

    int64_t sel_chunk_i = 0; // chunks of this layer so far (split scoring: one range mask input per chunk)
    // LLAMA_QSA_SPLIT_INDEXER=2: the split scoring with one exchange of candidates per layer instead of one per chunk
    static const bool split_once_env = [] { const char * e = getenv("LLAMA_QSA_SPLIT_INDEXER"); return e && atoi(e) == 2; }();
    const bool split_once = split_once_env && inp_kpool->split_cells != nullptr;

    // score and picks of the tokens [t0, t0 + nt) of the ubatch; the whole ubatch reads the tensors as they are
    auto build_score = [&](int64_t t0, int64_t nt, ggml_tensor ** top_k_out, const std::string & sfx) -> ggml_tensor * {
        const bool whole = nt == n_tokens;
        ggml_tensor * q_c    = whole ? q : ggml_view_3d(ctx0, q, idx_dim, n_idx_h, nt, q->nb[1], q->nb[2], t0*q->nb[2]);
        ggml_tensor * mask_c = whole ? inp_kpool->pool_mask :
            ggml_view_2d(ctx0, inp_kpool->pool_mask, inp_kpool->pool_mask->ne[0], nt, inp_kpool->pool_mask->nb[1], t0*inp_kpool->pool_mask->nb[1]);
        ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, nt), 1.0f/sqrtf((float) idx_dim));
        ggml_tensor * score = nullptr; // [n_pool, nt]
        if (inp_kpool->split_cells != nullptr) {
            // split scoring: each device scores and ranks its half of the pools, the candidates (score, pool) of both
            // are summed into one tensor (each device fills its own block) and merged into the picks
            GGML_ASSERT(idx_direct);
            ggml_tensor * rows   = kpool_cache.pooled_rows();
            ggml_tensor * k4     = ggml_view_4d(ctx0, rows, idx_dim, 1, rows->ne[1], 1, rows->nb[1], rows->nb[1], rows->nb[1]*rows->ne[1], 0);
            ggml_tensor * mask_s = inp_kpool->split_mask(ctx0, (size_t) (sel_chunk_i++), t0, nt);
            score = ggml_lightning_indexer_idx(ctx0, q_c, k4, weights, mask_s, inp_kpool->split_cells);
            cb(score, ("indexer_score" + sfx).c_str(), il);

            ggml_tensor * top_loc = ggml_top_k(ctx0, score, 2*n_top_pool); // [n_top_pool per device, nt], local rows
            cb(top_loc, ("indexer_top_k_loc" + sfx).c_str(), il);

            if (split_once) {
                // one exchange per layer: gather this chunk's candidates on each device and return them; the caller
                // concatenates the chunks and exchanges and merges them once (the score of the chunk is released here)
                ggml_tensor * gather_args[] = { top_loc, score, inp_kpool->split_ids };
                ggml_tensor * g = ggml_custom_4d(ctx0, GGML_TYPE_F32, 2*n_top_pool, nt, 2, 1, gather_args, 3, nullptr, GGML_N_TASKS_MAX,
                        const_cast<char *>("ggml_internal_topk_gather"));
                cb(g, ("indexer_topk_loc_cand" + sfx).c_str(), il);
                *top_k_out = g;
                return (ggml_tensor *) nullptr;
            }

            ggml_tensor * pack_args[] = { top_loc, score, inp_kpool->split_ids, inp_kpool->split_slot };
            ggml_tensor * cand = ggml_custom_4d(ctx0, GGML_TYPE_F32, 2*n_top_pool, nt, 2, 1, pack_args, 4, nullptr, GGML_N_TASKS_MAX,
                    const_cast<char *>("ggml_internal_topk_pack"));
            cb(cand, ("indexer_topk_cand" + sfx).c_str(), il);

            ggml_tensor * merge_args[] = { cand };
            ggml_tensor * top_k = ggml_custom_4d(ctx0, GGML_TYPE_I32, n_top_pool, nt, 1, 1, merge_args, 1, nullptr, GGML_N_TASKS_MAX,
                    const_cast<char *>("ggml_internal_topk_merge"));
            cb(top_k, ("indexer_top_k" + sfx).c_str(), il);
            *top_k_out = top_k;
            // LLAMA_QSA_SPLIT_CHECK=1 (debug): also scores and ranks every pool on both devices and compares the picks
            // on the CPU (ggml_internal_topk_check prints the tokens whose sets differ)
            static const bool split_check = [] { const char * e = getenv("LLAMA_QSA_SPLIT_CHECK"); return e && atoi(e) != 0; }();
            if (split_check) {
                ggml_tensor * score_ref = ggml_lightning_indexer_idx(ctx0, q_c, k4, weights, mask_c, inp_kpool->pooled_idx());
                ggml_tensor * top_ref   = ggml_top_k(ctx0, score_ref, n_top_pool);
                ggml_tensor * chk_args[] = { top_k, top_ref, score_ref };
                ggml_tensor * chk = ggml_custom_4d(ctx0, GGML_TYPE_I32, 1, 1, 1, 1, chk_args, 3, nullptr, 1,
                        const_cast<char *>("ggml_internal_topk_check"));
                cb(chk, ("indexer_topk_check" + sfx).c_str(), il);
                ggml_build_forward_expand(gf, chk);
            }
            // a masked pool comes out of the merge as -1, a dead pick for the row lists: they take no score
            return (ggml_tensor *) nullptr;
        }
        if (idx_direct) {
            ggml_tensor * rows = kpool_cache.pooled_rows();
            if (inp_kpool->aff_base >= 0) {
                // pool p's pooled key is in row aff_base + kpool*p + kpool - 1: a strided view, no row list
                // (compact pooled keys: in the consecutive slots from (aff_base + kpool - 1) / kpool on)
                const size_t rs = rows->nb[1];
                ggml_tensor * k4 = inp_kpool->compact ?
                    ggml_view_4d(ctx0, rows, idx_dim, 1, n_pool, 1, rs, rs, rs*n_pool,
                        (size_t) ((inp_kpool->aff_base + kpool - 1)/kpool)*rs) :
                    ggml_view_4d(ctx0, rows, idx_dim, 1, n_pool, 1, rs, kpool*rs, kpool*rs*n_pool,
                        (size_t) (inp_kpool->aff_base + kpool - 1)*rs);
                score = ggml_lightning_indexer_idx(ctx0, q_c, k4, weights, mask_c, nullptr);
            } else {
                ggml_tensor * k4 = ggml_view_4d(ctx0, rows, idx_dim, 1, rows->ne[1], 1, rows->nb[1], rows->nb[1], rows->nb[1]*rows->ne[1], 0);
                score = ggml_lightning_indexer_idx(ctx0, q_c, k4, weights, mask_c, inp_kpool->pooled_idx());
            }
        } else {
            score = ggml_lightning_indexer(ctx0, q_c, pooled, weights, mask_c);
        }
        cb(score, ("indexer_score" + sfx).c_str(), il);

        ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, nt], unordered
        cb(top_k, ("indexer_top_k" + sfx).c_str(), il);
        *top_k_out = top_k;
        return score;
    };

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (inp_kpool->n_group > 0) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        const int64_t n_group = inp_kpool->n_group;
        const int64_t n_res   = llm_graph_input_kpool::n_sel_rows(inp_kpool->n_sel, n_group);

        // LLAMA_QSA_SEL_CHUNK=N (a multiple of the row group, 0 = off): a ubatch of more than N tokens runs the score,
        // the picks and the row lists in chunks of N tokens. The score is [n_pool, n_tokens] f32 (537 MiB for 512
        // tokens at 1M): each chunk is expanded into the graph before the next one, so one chunk's score is alive at a
        // time. Rows, picks and row groups are independent, the lists are the ones of the single pass.
        static const int64_t sel_chunk_env = [] { const char * e = getenv("LLAMA_QSA_SEL_CHUNK"); return e ? (int64_t) atoll(e) : 0; }();
        const int64_t sel_chunk = sel_chunk_env > 0 && sel_chunk_env % n_group == 0 && n_tokens > sel_chunk_env ? sel_chunk_env : n_tokens;

        ggml_tensor * sel = nullptr;
        *sel_rows = nullptr;
        ggml_tensor * split_cand = nullptr; // split_once: the candidates of the chunks so far, [2*n_top_pool, tokens, 2]
        for (int64_t t0 = 0, nt = 0; t0 < n_tokens; t0 += nt) {
            nt = std::min<int64_t>(sel_chunk, n_tokens - t0);
            if (n_tokens - t0 - nt < 16) {
                // a remainder below 16 tokens joins this chunk: the indexer with the range mask takes 1-2 or at least 16
                // tokens, a chunk of 3-15 would leave the device (and end the device graph in a view of a host input)
                nt = n_tokens - t0;
            }
            const bool    whole = nt == n_tokens;
            const std::string sfx = t0 == 0 ? "" : "_c" + std::to_string(t0/sel_chunk);

            ggml_tensor * top_k = nullptr;
            ggml_tensor * score = build_score(t0, nt, &top_k, sfx);
            if (split_once) {
                // top_k holds this chunk's gathered candidates (still split between the devices)
                ggml_build_forward_expand(gf, top_k);
                split_cand = split_cand ? ggml_concat(ctx0, split_cand, top_k, 1) : top_k;
                continue;
            }
            ggml_tensor * tail  = whole ? inp_kpool->tail_idxs :
                ggml_view_2d(ctx0, inp_kpool->tail_idxs, inp_kpool->tail_idxs->ne[0], nt, inp_kpool->tail_idxs->nb[1], t0*inp_kpool->tail_idxs->nb[1]);

            // contiguous pools: the member cells follow from the rep cells, see llm_graph_input_kpool::use_rep
            auto rows_op = [&](ggml_type type) {
                return inp_kpool->pool_idxs ?
                    ggml_top_k_rows    (ctx0, top_k, score, inp_kpool->pool_idxs, tail, inp_kpool->n_kv, n_res, n_group, type) :
                    inp_kpool->aff_base >= 0 ?
                    ggml_top_k_rows_affine(ctx0, top_k, score, kpool, inp_kpool->aff_base, tail, inp_kpool->n_kv, n_res, n_group, type) :
                    ggml_top_k_rows_rep(ctx0, top_k, score, inp_kpool->pool_cells, kpool, tail, inp_kpool->n_kv, n_res, n_group, type);
            };
            ggml_tensor * rows_c = rows_op(GGML_TYPE_I32); // [n_res, n_groups]
            ggml_tensor * sel_c  = rows_op(type_mask);     // [n_res, n_groups*n_group]
            if (!whole) {
                // this chunk's nodes go into the graph now, so its score is released before the next chunk's
                ggml_build_forward_expand(gf, rows_c);
                ggml_build_forward_expand(gf, sel_c);
            }
            *sel_rows = *sel_rows ? ggml_concat(ctx0, *sel_rows, rows_c, 1) : rows_c;
            sel       = sel       ? ggml_concat(ctx0, sel,       sel_c,  1) : sel_c;
        }
        if (split_once) {
            // the candidates of the whole ubatch: each device fills its block, one exact all-reduce, one merge, and
            // the row lists of the whole ubatch (they take no score, so nothing large is alive here)
            ggml_tensor * place_args[] = { split_cand, inp_kpool->split_slot };
            ggml_tensor * cand = ggml_custom_4d(ctx0, GGML_TYPE_F32, 2*n_top_pool, n_tokens, 2, 1, place_args, 2, nullptr, GGML_N_TASKS_MAX,
                    const_cast<char *>("ggml_internal_topk_place"));
            cb(cand, "indexer_topk_cand", il);
            ggml_tensor * merge_args[] = { cand };
            ggml_tensor * top_k = ggml_custom_4d(ctx0, GGML_TYPE_I32, n_top_pool, n_tokens, 1, 1, merge_args, 1, nullptr, GGML_N_TASKS_MAX,
                    const_cast<char *>("ggml_internal_topk_merge"));
            cb(top_k, "indexer_top_k", il);
            auto rows_all = [&](ggml_type type) {
                return inp_kpool->pool_idxs ?
                    ggml_top_k_rows    (ctx0, top_k, nullptr, inp_kpool->pool_idxs, inp_kpool->tail_idxs, inp_kpool->n_kv, n_res, n_group, type) :
                    ggml_top_k_rows_rep(ctx0, top_k, nullptr, inp_kpool->pool_cells, kpool, inp_kpool->tail_idxs, inp_kpool->n_kv, n_res, n_group, type);
            };
            *sel_rows = rows_all(GGML_TYPE_I32);
            sel       = rows_all(type_mask);
        }
        cb(*sel_rows, "indexer_sel_rows", il);
        cb(sel, "indexer_sel", il);
        qwen4exp_debug_sum(ctx0, gf, q, "dbg_indexer_q", il);
        qwen4exp_debug_sum(ctx0, gf, *sel_rows, "dbg_sel_rows", il);
        qwen4exp_debug_sum(ctx0, gf, sel, "dbg_sel", il);

        // probed with the row-list attention: a backend without the op keeps the mask path
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, *sel_rows, il});
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, sel,       il});

        return sel;
    }

    ggml_tensor * top_k = nullptr;
    ggml_tensor * score = build_score(0, n_tokens, &top_k, "");

    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        ggml_tensor *             sel_rows,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = nullptr;
    if (sel_rows) {
        // one slice per group of tokens over the group's list of cells, K/V are shared by the slices
        const int64_t n_group  = sel->ne[1]/sel_rows->ne[1];
        const int64_t n_tokens = q->ne[2];
        GGML_ASSERT(k->ne[3] == 1 && sel->ne[1] == n_group*sel_rows->ne[1]);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], n_group, 1, sel_rows->ne[1]);
        cb(sel, "kq_mask_qsa", il);

        // pad the queries to whole groups, the padding rows see no cells and are dropped
        // decode pads by 0 rows: every graph then has the nodes of the reserved prompt graph and reuses its allocation,
        // where a view of q in place of the pad would let q's memory be reused before the attention reads it
        q = ggml_pad(ctx0, q, 0, 0, n_group*sel_rows->ne[1] - n_tokens, 0);
        cb(q, "q_qsa", il);

        cur = build_attn_mha(q, k, v, sel, sel_rows, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
        cur = ggml_view_2d(ctx0, cur, cur->ne[0], n_tokens, cur->nb[1], 0);
    } else {
        // the selection replaces the kq_mask: split it into the streams of the K view
        const int64_t n_stream = k->ne[3];
        GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
        cb(sel, "kq_mask_qsa", il);

        cur = build_attn_mha(q, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
    }
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * sel_rows = nullptr;
    ggml_tensor * sel = qsa ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, &sel_rows, il) : nullptr;

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, sel_rows, inp_kpool->n_sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    llm_conv_allow_view = true; // only ggml_ssm_conv reads it, which takes the channels-first view (LLAMA_CONV_NO_CONT)
    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);
    llm_conv_allow_view = false;

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    // the n-gram hashes read the token ids of the ubatch and of the cells (llama_kv_cell_ext::tok)
    bool uses_token_ids() const override { return true; }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        // LLAMA_PLE_PREFETCH_SKIP_SMALL=N: no page-prefetch hint for ubatches of N tokens or fewer (decode steps).
        // The hint is one madvise(MADV_WILLNEED) per page range of the lazily mapped table, ~0.05 ms per 8-token
        // decode with warm pages; the rows read by get_rows are the same either way (a cold row then costs a page
        // fault inside the graph's CPU part instead of a readahead issued here). 0 = always hint (default).
        static const int64_t skip_small = [] { const char * e = getenv("LLAMA_PLE_PREFETCH_SKIP_SMALL"); return e ? (int64_t) atoll(e) : (int64_t) 0; }();
        static std::atomic<int64_t> n_hint{0}, n_skip{0};
        static struct ple_stats_printer {
            ~ple_stats_printer() {
                if (skip_small > 0) {
                    fprintf(stderr, "LLAMA_PLE_PREFETCH_SKIP_SMALL=%lld at exit: %lld hints, %lld skipped\n", (long long) skip_small,
                        (long long) n_hint.load(), (long long) n_skip.load());
                }
            }
        } ple_stats;
        const bool prefetch = model.can_prefetch.count(ple);
        if (prefetch) {
            if (skip_small > 0 && n_tokens <= skip_small) {
                n_skip++;
            } else {
                llama_prefetch_rows(ple, idx.data(), idx.size());
                n_hint++;
            }
            if (skip_small > 0) {
                const int64_t c = n_hint.load() + n_skip.load();
                if (c <= 2 || c % 5000 == 0) {
                    LLAMA_LOG_WARN("%s: LLAMA_PLE_PREFETCH_SKIP_SMALL=%lld: %lld hints, %lld skipped (n_tokens %lld)\n", __func__,
                        (long long) skip_small, (long long) n_hint.load(), (long long) n_skip.load(), (long long) n_tokens);
                }
            }
        }
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn());

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * w = model.layers[il].ple_conv1d;

    // LLAMA_PLE_CONV_SHIFT=1: the conv as the sum of kern shifted copies, each scaled by its tap (elementwise ops on
    // views of the padded input), instead of im2col + a batched F32 matmul. The matmul goes through cuBLAS, whose
    // handle and workspace cost ~98 MiB of VRAM per device in every scheduler lane, and the im2col output is
    // kern x tokens x hc_dim floats in the compute buffer. The order of the sum differs from the matmul's, so the
    // result differs from the matmul's (which also runs in half precision when the taps are F16).
    static const bool conv_shift = [] { const char * e = getenv("LLAMA_PLE_CONV_SHIFT"); return e && atoi(e) != 0; }();
    ggml_tensor * conv_out = nullptr;
    if (conv_shift && ggml_nelements(w) == kern * hc_dim) {
        // the taps are stored as F16: the matmul path computes in half precision, here the sum is in F32
        ggml_tensor * wf = w->type == GGML_TYPE_F32 ? w : ggml_cast(ctx0, w, GGML_TYPE_F32);
        ggml_tensor * w2 = ggml_reshape_2d(ctx0, wf, kern, hc_dim); // [kern, hc_dim]
        ggml_tensor * acc = nullptr;                               // [n_seq_tokens, hc_dim, n_seqs]
        for (int64_t k = 0; k < kern; k++) {
            ggml_tensor * xk = ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs, padded->nb[1], padded->nb[2], k*dil*padded->nb[0]);
            ggml_tensor * wk = ggml_view_2d(ctx0, w2, 1, hc_dim, w2->nb[1], k*w2->nb[0]); // [1, hc_dim]: tap k of every channel
            ggml_tensor * term = ggml_mul(ctx0, xk, wk);
            acc = acc ? ggml_add(ctx0, acc, term) : term;
        }
        conv_out = ggml_cont(ctx0, ggml_permute(ctx0, acc, 1, 0, 2, 3)); // [hc_dim, n_seq_tokens, n_seqs]
    } else {
        ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
        ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
        ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
        ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
        ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
        y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
        conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
