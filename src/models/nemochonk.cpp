// Adapted from ggml-org/llama.cpp, 80ca635e13fe and #35052 (MIT, see LICENSE).
// Copyright (c) 2023-2026 The ggml authors
#include "../llama-moe-tensor-loader.h"
#include "../llama-moe-slot.h"
#include "models.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, expert_ff, hparams.n_layer);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
    if (hparams.nextn_predict_layers > 1 || hparams.n_layer <= hparams.nextn_predict_layers) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
        hparams.recurrent_layer_arr[i] = hparams.n_head_kv(i) == 0;
        if (!hparams.is_recurrent(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (expert_ff[i] == 0) {
            continue;
        }
        if (hparams.n_expert_used == 0 || hparams.n_expert_used > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                expert_ff[i] > max_width ||
                expert_ff[i] > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    const bool draft = hparams.nextn_predict_layers != 0;
    if (draft && (moe_slot_bank_enabled() || !expert_ff[n_layer - 1] ||
                  hparams.is_recurrent(n_layer - 1) || hparams.n_ff(n_layer - 1))) {
        throw std::runtime_error("expected a standalone NemoChonk MTP attention and MoE block");
    }
    // Some MTP files include their own vocabulary matrices. Compact heads share both.
    if (!draft || ml.get_tensor_meta("token_embd.weight")) {
        tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
        output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    }
    if (!draft) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    const bool streaming = moe_slot_bank_enabled();
    llama_moe_tensor_loader routed(*this, ml);
    const auto load_expert = [&](const LLM_TN_IMPL & name, const std::initializer_list<int64_t> & dims) {
        return streaming ? routed.create(name, dims, 0) : create_tensor(name, dims, 0);
    };

    for (int i = draft ? n_layer - 1 : 0; i < n_layer; ++i) {
        auto & l = layers[i];

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", i), {2*n_embd, n_embd}, 0);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM, "weight", i), {n_embd}, 0);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM, "weight", i), {n_embd}, 0);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, 0);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recurrent(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wqkv_gate         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, 0);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, 0);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, 0);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, 0);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, 0);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, 0);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, 0);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, 0);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, 0);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, 0);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, 0);
        }

        if (!hparams.n_ff(i) && !expert_ff[i]) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, 0);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!expert_ff[i]) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = expert_ff[i];

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, 0);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, 0);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, 0);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, 0);
            l.ffn_up_exps      = load_expert(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert});
            l.ffn_down_exps    = load_expert(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert});
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, 0);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, 0);
        }
    }
    if (streaming) {
        routed.finish();
    }
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_nemochonk::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft != (hparams.nextn_predict_layers != 0)) {
        throw std::runtime_error("NemoChonk MTP requires a separate prediction head");
    }
    const auto * vocab_model = &model;
    if (draft) {
        const auto * target = llama_get_model(cparams.ctx_other);
        if (target->arch != LLM_ARCH_NEMOCHONK || !target->tok_embd || !target->output ||
            target->hparams.n_embd != hparams.n_embd || target->vocab.n_tokens() != model.vocab.n_tokens() ||
            target->hparams.n_layer + 1 != hparams.n_layer) {
            throw std::runtime_error("incompatible NemoChonk MTP target");
        }
        if (!model.tok_embd) {
            vocab_model = target;
        }
    }
    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();
    auto * x = draft ? build_mtp(inp, vocab_model->tok_embd) : build_trunk(inp);
    // NemoChonk predicts from the normalized readout, including all prompt positions.
    if (cparams.embeddings_pre_norm && !cparams.embeddings_pre_norm_masked) {
        res->t_h_pre_norm = x;
        ggml_build_forward_expand(gf, x);
    }
    if (ids) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    if (cparams.embeddings_pre_norm && cparams.embeddings_pre_norm_masked) {
        res->t_h_pre_norm = x;
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    res->t_logits = build_lora_mm(vocab_model->output, x);
    cb(res->t_logits, "result_output", -1);
    ggml_build_forward_expand(gf, res->t_logits);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    auto * x = build_inp_embd(model.tok_embd);

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
        if (hparams.is_recurrent(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il);
        }
        write(l.hc_attn_mix, l.hc_attn_write, cur);
        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (shortcut) {
                // Approximate the next shortcut before this FFN updates the streams.
                // Skip intervening dense blocks when choosing the router.
                if (moe_slots) {
                    ggml_tensor * pred = nullptr;
                    const int target = moe_slots->lookahead_target(il);
                    if (moe_decode_phase && moe_slots->lookahead_prefetch_enabled() && target >= 0) {
                        const auto & next = model.layers[target];
                        auto * input = read(next.hc_moe_read, next.ffn_pre_exp_norm, target);
                        auto * scores = build_lora_mm(next.ffn_gate_inp, input);
                        if (!hparams.router_bias_on_logits) {
                            scores = ggml_sigmoid(ctx0, scores);
                        }
                        if (next.ffn_exp_probs_b) {
                            scores = ggml_add(ctx0, scores, next.ffn_exp_probs_b);
                        }
                        pred = ggml_argsort_top_k(ctx0, scores, moe_slots->lookahead_prefetch_depth());
                        cb(pred, "prefetch_topk", il);
                        ggml_build_forward_expand(gf, pred);
                    }
                    moe_slots->set_lookahead_pred(pred);
                }
                cur = build_moe(cur, shortcut, il);
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr, nullptr,
                        nullptr, nullptr, nullptr,
                        l.ffn_down, nullptr, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
        // TensorFold's DFlash2 taps read the combined residual streams after the
        // block. Keep every position for draft KV injection, including prompt rows.
        if (il + 1 < n_layer && cparams.embeddings_layer_inp[il]) {
            auto * block = read(model.hc_head_read, model.output_norm, -1);
            res->t_layer_inp[il] = block;
            ggml_build_forward_expand(gf, block);
        }
    }
    auto * output = read(model.hc_head_read, model.output_norm, -1);
    res->t_layer_inp[n_layer - 1] = output;
    return output;
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp, ggml_tensor * embedding) {
    const int il = n_layer - 1;
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->h);
    auto * e = ubatch.token ? ggml_get_rows(ctx0, embedding, input->tokens) : input->embd;
    auto * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    auto * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il));
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * routed = build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il);
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    auto * mask = build_indexer_mask(inp, x, il);
    return build_attn(inp->get_attn(), l.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il, mask);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr, nullptr,
            nullptr, nullptr, nullptr,
            l.ffn_down_shexp, nullptr, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    if (n_tokens > 1 && moe_decode_phase && moe_slots && moe_slots->uses_layer(il)) {
        // Metal submits the shared FFN before waiting for the expert reads.
        cb(shared, "ffn_shexp", il);
        les_parallel_ffn = shared;
    }
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            moe_decode_phase && l.ffn_up_exps_dec ? l.ffn_up_exps_dec : l.ffn_up_exps,
            nullptr,
            moe_decode_phase && l.ffn_down_exps_dec ? l.ffn_down_exps_dec : l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used,
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = n_tokens / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads*tokens, 1, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));

    // Score each cached key per head, rectify before weighting, then
    // exclude future tokens before top-k selection and again after scatter.
    auto * mask = ggml_cast(ctx0, attn->get_kq_mask(), GGML_TYPE_F32);
    const int64_t n_kv = keys->ne[2];
    keys = ggml_view_4d(ctx0, keys, dim, n_kv, 1, streams, keys->nb[2], keys->nb[3], keys->nb[3], 0);
    weights = ggml_reshape_4d(ctx0, weights, heads, 1, tokens, streams);

    // Each query selects keys independently. Bound the four-head FP32 score
    // tensor and its transpose to about 128 MiB each. Only single-stream
    // chunks occupy contiguous rows in all three inputs.
    constexpr int64_t budget = 128LL * 1024 * 1024;
    const int64_t rows = budget / (n_kv * heads * (int64_t) sizeof(float));
    const int64_t limit = streams == 1 ? std::max<int64_t>(64, rows / 32 * 32) : tokens;
    ggml_tensor * indices = nullptr;
    for (int64_t first = 0; first < tokens; ) {
        const int64_t left = tokens - first;
        // Keep tile boundaries aligned without leaving a mat-vec-sized tail.
        const int64_t nt = left <= limit ? left : (left - limit < 32 ? limit - 32 : limit);
        const bool all = nt == tokens;
        auto * qc = all ? q : ggml_view_2d(ctx0, q, dim, heads*nt, q->nb[1], first*heads*q->nb[1]);
        auto * wc = all ? weights : ggml_view_3d(ctx0, weights, heads, 1, nt,
                weights->nb[1], weights->nb[2], first*weights->nb[2]);
        auto * mc = all ? mask : ggml_view_2d(ctx0, mask, n_kv, nt, mask->nb[1], first*mask->nb[1]);

        auto * scores = ggml_mul_mat(ctx0, keys, qc);
        scores = ggml_reshape_4d(ctx0, ggml_relu(ctx0, scores), n_kv, heads, nt, streams);
        scores = ggml_cont(ctx0, ggml_permute(ctx0, scores, 1, 0, 2, 3));
        scores = ggml_sum_rows(ctx0, ggml_mul(ctx0, scores, wc));
        scores = ggml_add(ctx0, ggml_reshape_4d(ctx0, scores, n_kv, nt, 1, streams), mc);
        cb(scores, "indexer_score", il);
        auto * selected = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
        // Visit prior chunks first so their score and top-k scratch can be reused.
        indices = indices ? ggml_concat(ctx0, indices, selected, 1) : selected;
        first += nt;
    }
    cb(indices, "indexer_top_k", il);
    const int64_t count = indices->ne[0];
    auto * sparse = ggml_reshape_4d(ctx0, ggml_fill(ctx0, mask, -INFINITY), 1, n_kv, tokens, streams);
    auto * zeros = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, count, tokens, streams), 0);
    sparse = ggml_set_rows(ctx0, sparse, zeros, ggml_reshape_3d(ctx0, indices, count, tokens, streams));
    sparse = ggml_add(ctx0, ggml_reshape_4d(ctx0, sparse, n_kv, tokens, 1, streams), mask);
    return ggml_cast(ctx0, sparse, attn->get_kq_mask()->type);
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    auto * qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
    qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // decay on the first update, read on the last one
    // Metal pads only on the right. Prepend zero queries with concat.
    auto * zeros = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, d, h, r - 1, n_tokens), 0);
    q = ggml_concat(ctx0, zeros, q, 2);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    auto * states = inp->mctx->get_s_l(il);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wqkv_gate, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
