#include "models.h"
#include "llama-loop-adapter.h"
#include "llama-memory-recurrent.h"

namespace {

constexpr float LOOP_RMS_EPS   = 1e-5f;
constexpr float LOOP_MATCH_EPS = 1e-6f;

ggml_tensor * build_std_rms_norm(ggml_context * ctx0, ggml_tensor * x, ggml_tensor * w) {
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, LOOP_RMS_EPS), w);
}

ggml_tensor * build_rms_match(ggml_context * ctx0, ggml_tensor * src, ggml_tensor * ref) {
    ggml_tensor * src_norm = ggml_rms_norm(ctx0, src, LOOP_MATCH_EPS);
    ggml_tensor * ref_ms   = ggml_mean(ctx0, ggml_sqr(ctx0, ref));
    ggml_tensor * ref_rms  = ggml_sqrt(ctx0, ggml_scale_bias(ctx0, ref_ms, 1.0f, LOOP_MATCH_EPS));
    return ggml_mul(ctx0, src_norm, ref_rms);
}

ggml_tensor * build_workspace_entry(
        ggml_context * ctx0,
        ggml_tensor * anchor,
        ggml_tensor * m_prev,
        const llama_loop_entry & entry,
        int extra_pass) {
    ggml_tensor * ns    = build_std_rms_norm(ctx0, m_prev, entry.norm_s);
    ggml_tensor * na    = build_std_rms_norm(ctx0, anchor, entry.norm_a);
    ggml_tensor * s_hat = build_rms_match(ctx0, ns, anchor);
    ggml_tensor * cat   = ggml_concat(ctx0, ns, na, 0);
    ggml_tensor * delta = ggml_mul_mat(ctx0, entry.entry_b, ggml_mul_mat(ctx0, entry.entry_a, cat));
    ggml_tensor * diff  = ggml_sub(ctx0, s_hat, anchor);
    ggml_tensor * out   = ggml_add(ctx0, anchor, ggml_mul(ctx0, diff, entry.gs_eff[extra_pass]));
    return ggml_add(ctx0, out, ggml_mul(ctx0, delta, entry.gm_eff[extra_pass]));
}

ggml_tensor * build_cross_pass_mixer(
        ggml_context * ctx0,
        ggml_tensor * x,
        ggml_tensor * m_prev,
        const llama_loop_core_step & step,
        int extra_pass) {
    ggml_tensor * u     = build_std_rms_norm(ctx0, m_prev, step.mix_norm);
    ggml_tensor * delta = ggml_mul_mat(ctx0, step.mix_b, ggml_mul_mat(ctx0, step.mix_a, u));
    ggml_tensor * out   = ggml_add(ctx0, x, ggml_mul(ctx0, x, step.dk_eff[extra_pass]));
    return ggml_add(ctx0, out, ggml_mul(ctx0, delta, step.g_eff[extra_pass]));
}

ggml_tensor * apply_loop_lora(
        ggml_context * ctx0,
        ggml_tensor * base_out,
        ggml_tensor * x_primal,
        const llama_loop_lora_site * site,
        int extra_pass) {
    if (!site || !site->lora_a || !site->lora_b) {
        return base_out;
    }
    ggml_tensor * h = ggml_mul_mat(ctx0, site->lora_a, x_primal);
    if (extra_pass >= 0) {
        h = ggml_mul(ctx0, h, site->gate_eff[extra_pass]);
    } else if (site->coda_scale != 1.0f) {
        h = ggml_scale(ctx0, h, site->coda_scale);
    }
    ggml_tensor * delta = ggml_mul_mat(ctx0, site->lora_b, h);
    return ggml_add(ctx0, base_out, delta);
}

struct layer_loop_loras {
    const llama_loop_lora_site * attn_qkv  = nullptr;
    const llama_loop_lora_site * ssm_alpha = nullptr;
    const llama_loop_lora_site * ssm_beta  = nullptr;
    const llama_loop_lora_site * ssm_out   = nullptr;
    const llama_loop_lora_site * attn_q    = nullptr;
    const llama_loop_lora_site * attn_k    = nullptr;
    const llama_loop_lora_site * attn_v    = nullptr;
    const llama_loop_lora_site * attn_o    = nullptr;
    const llama_loop_lora_site * ffn_up    = nullptr;
    const llama_loop_lora_site * ffn_down  = nullptr;
    int extra_pass = -1; // >= 0 for core passes p >= 1, -1 for ungated coda
};

template <typename StepT>
layer_loop_loras make_layer_loras(const StepT & s, int extra_pass) {
    layer_loop_loras l;
    l.attn_qkv   = s.attn_qkv.lora_a  ? &s.attn_qkv  : nullptr;
    l.ssm_alpha  = s.ssm_alpha.lora_a ? &s.ssm_alpha : nullptr;
    l.ssm_beta   = s.ssm_beta.lora_a  ? &s.ssm_beta  : nullptr;
    l.ssm_out    = s.ssm_out.lora_a   ? &s.ssm_out   : nullptr;
    l.attn_q     = s.attn_q.lora_a    ? &s.attn_q    : nullptr;
    l.attn_k     = s.attn_k.lora_a    ? &s.attn_k    : nullptr;
    l.attn_v     = s.attn_v.lora_a    ? &s.attn_v    : nullptr;
    l.attn_o     = s.attn_o.lora_a    ? &s.attn_o    : nullptr;
    l.ffn_up     = s.ffn_up.lora_a    ? &s.ffn_up    : nullptr;
    l.ffn_down   = s.ffn_down.lora_a  ? &s.ffn_down  : nullptr;
    l.extra_pass = extra_pass;
    return l;
}

} // namespace

struct llama_model_qwen35::graph_loop : public llm_build_delta_net_base {
    graph_loop(const llm_graph_params & params) : llm_build_delta_net_base(params) {
        const auto & m = static_cast<const llama_model_qwen35 &>(model);
        GGML_ASSERT(m.loop_adapter != nullptr);
        const auto & adp = *m.loop_adapter;

        const int64_t n_embd_head = hparams.n_embd_head_v();
        GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

        const int n_phys     = m.loop_n_phys;
        const int core_start = (int) adp.meta.core_start;
        const int core_end   = (int) adp.meta.core_end;
        const int n_core     = core_end - core_start;
        const int T          = (int) adp.n_passes;
        const int n_coda_lr  = (int) adp.meta.coda_lora_layers;

        ggml_tensor * inpL = build_inp_embd(model.tok_embd);
        cb(inpL, "model.input_embed", -1);

        auto * inp = build_inp_mem_hybrid();

        ggml_tensor * inp_pos     = build_inp_pos();
        ggml_tensor * inp_out_ids = build_inp_out_ids();

        ggml_tensor * inp_cd_mask = nullptr;
        if (adp.has_loop_cd()) {
            auto cd_inp = std::make_unique<llm_graph_input_loop_cd>(params.loop_think, adp.cd_think_only);
            cd_inp->mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
            ggml_set_input(cd_inp->mask);
            inp_cd_mask = cd_inp->mask;
            res->add_input(std::move(cd_inp));
        }

        const layer_loop_loras no_loras{};

        auto run_layer = [&](ggml_tensor * h_in, int il, bool is_last_layer, const layer_loop_loras & loras_l) -> ggml_tensor * {
            res->t_layer_inp[il] = h_in;

            ggml_tensor * inpSA = h_in;
            ggml_tensor * cur   = build_norm(h_in, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);
            ggml_build_forward_expand(gf, cur);

            if (hparams.is_recr(il)) {
                cur = build_layer_attn_linear(inp->get_recr(), cur, il, loras_l);
            } else {
                cur = build_layer_attn(inp->get_attn(), cur, inp_pos, il, loras_l);
            }

            if (is_last_layer && crop_before_nextn(inp_out_ids)) {
                cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
                inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
            }

            cur = ggml_add(ctx0, cur, inpSA);
            cb(cur, "attn_residual", il);

            ggml_tensor * ffn_residual   = cur;
            ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(attn_post_norm, "attn_post_norm", il);

            cur = build_layer_ffn(attn_post_norm, il, loras_l);
            cb(cur, "ffn_out", il);

            cur = ggml_add(ctx0, cur, ffn_residual);
            cb(cur, "post_ffn", il);

            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);
            return cur;
        };

        // 1. Prelude: physical layers [0, core_start)
        for (int il = 0; il < core_start; ++il) {
            inpL = run_layer(inpL, il, false, no_loras);
        }

        ggml_tensor * anchor  = inpL;
        ggml_tensor * m_first = nullptr;
        ggml_tensor * m_prev  = nullptr;
        ggml_tensor * m_penult = nullptr;

        // 2. Looped core: T passes over [core_start, core_end)
        for (int p = 0; p < T; ++p) {
            ggml_tensor * x = nullptr;
            if (p == 0) {
                x = anchor;
                for (int i = 0; i < n_core; ++i) {
                    const int il = core_start + i;
                    x = run_layer(x, il, false, no_loras);
                }
                m_first = x;
            } else {
                const int e = p - 1;
                x = build_workspace_entry(ctx0, anchor, m_prev, adp.entry, e);
                cb(x, "loop_workspace_entry", p);
                for (int i = 0; i < n_core; ++i) {
                    const int il = n_phys + e * n_core + i;
                    x = build_cross_pass_mixer(ctx0, x, m_prev, adp.core[i], e);
                    cb(x, "loop_cross_pass_mixer", il);
                    x = run_layer(x, il, false, make_layer_loras(adp.core[i], e));
                }
            }
            if (p == T - 2) {
                m_penult = x;
            }
            m_prev = x;
        }

        ggml_tensor * cur = m_prev;

        // 3. Optional LoopCD-Hidden (post-core, pre-coda), masked per-token for CUDA Graph safety.
        if (adp.has_loop_cd()) {
            ggml_tensor * m_ref     = (adp.cd_ref == LLAMA_LOOP_CD_REF_FIRST) ? m_first : m_penult;
            ggml_tensor * h_ext     = ggml_add(ctx0, cur, ggml_scale(ctx0, ggml_sub(ctx0, cur, m_ref), adp.cd_omega));
            ggml_tensor * h_matched = build_rms_match(ctx0, h_ext, cur);
            cur = ggml_add(ctx0, cur, ggml_mul(ctx0, ggml_sub(ctx0, h_matched, cur), inp_cd_mask));
            cb(cur, "loop_cd_hidden", -1);
        }

        // 4. Coda: physical layers [core_end, n_phys), ungated coda LoRAs on [core_end, core_end + n_coda_lr)
        inpL = cur;
        for (int il = core_end; il < n_phys; ++il) {
            const int coda_i = il - core_end;
            const bool is_last = (il == n_phys - 1);
            if (coda_i < n_coda_lr) {
                inpL = run_layer(inpL, il, is_last, make_layer_loras(adp.coda[coda_i], -1));
            } else {
                inpL = run_layer(inpL, il, is_last, no_loras);
            }
        }

        cur = inpL;
        cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

        cb(cur, "h_nextn", -1);
        res->t_h_nextn = cur;

        if (crop_after_nextn(inp_out_ids)) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }

        cb(cur, "result_norm", -1);
        res->t_embd = cur;

        if (model.cls_out) {
            ggml_tensor * embd = build_lora_mm(model.cls_out, cur);
            if (model.cls_out_b) {
                embd = ggml_add(ctx0, embd, model.cls_out_b);
            }
            cb(embd, "result_embd_proj", -1);
            res->t_embd = embd;
            ggml_build_forward_expand(gf, embd);
        }

        cur = build_lora_mm(model.output, cur);
        cb(cur, "result_output", -1);
        res->t_logits = cur;
    }

private:
    std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(
            ggml_tensor * input,
            int il,
            const layer_loop_loras & loras_l) {
        const int64_t n_seqs       = ubatch.n_seqs;
        const int64_t n_seq_tokens = ubatch.n_seq_tokens;

        if (model.layers[il].wqkv_z) {
            ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
            cb(qkvz, "linear_attn_qkvz", il);

            const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
            const int64_t n_qkv = qkvz->ne[0] - n_z;

            ggml_tensor * qkv_2d = ggml_view_2d(ctx0, qkvz, n_qkv, n_seq_tokens * n_seqs, qkvz->nb[1], 0);
            if (loras_l.attn_qkv) {
                qkv_2d = apply_loop_lora(ctx0, ggml_cont_2d(ctx0, qkv_2d, n_qkv, n_seq_tokens * n_seqs), input, loras_l.attn_qkv, loras_l.extra_pass);
            }
            ggml_tensor * qkv_mixed = loras_l.attn_qkv
                ? ggml_reshape_3d(ctx0, qkv_2d, n_qkv, n_seq_tokens, n_seqs)
                : ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
            cb(qkv_mixed, "linear_attn_qkv_mixed", il);

            ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
            cb(z, "z", il);
            return { qkv_mixed, z };
        }

        ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
        qkv_mixed = apply_loop_lora(ctx0, qkv_mixed, input, loras_l.attn_qkv, loras_l.extra_pass);
        qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
        cb(z, "z", il);
        return { qkv_mixed, z };
    }

    ggml_tensor * build_norm_gated(ggml_tensor * input, ggml_tensor * weights, ggml_tensor * gate, int layer) {
        ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
        ggml_tensor * gated_silu = ggml_silu(ctx0, gate);
        return ggml_mul(ctx0, normalized, gated_silu);
    }

    ggml_tensor * build_layer_attn(
            llm_graph_input_attn_kv * inp,
            ggml_tensor * cur,
            ggml_tensor * inp_pos,
            int il,
            const layer_loop_loras & loras_l) {
        const int64_t n_embd_head = hparams.n_embd_head_v();
        GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

        auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                n_embd_head * 2, n_head,
                n_embd_head,     n_head_kv,
                n_embd_head,     n_head_kv,
                il, false);

        Qcur_full = apply_loop_lora(ctx0, Qcur_full, cur, loras_l.attn_q, loras_l.extra_pass);
        Kcur      = apply_loop_lora(ctx0, Kcur,      cur, loras_l.attn_k, loras_l.extra_pass);
        Vcur      = apply_loop_lora(ctx0, Vcur,      cur, loras_l.attn_v, loras_l.extra_pass);

        cb(Qcur_full, "Qcur_full", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
        Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);

        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);

        ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
        gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);

        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

        Qcur = build_rope(Qcur, inp_pos, il);
        Kcur = build_rope(Kcur, inp_pos, il);

        const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

        cur = build_attn(inp, nullptr, nullptr, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));

        ggml_tensor * attn_in = cur;
        cur = build_lora_mm(model.layers[il].wo, attn_in);
        cur = apply_loop_lora(ctx0, cur, attn_in, loras_l.attn_o, loras_l.extra_pass);
        cb(cur, "attn_output", il);
        return cur;
    }

    ggml_tensor * build_layer_attn_linear(
            llm_graph_input_rs * inp,
            ggml_tensor * cur,
            int il,
            const layer_loop_loras & loras_l) {
        const auto * mctx_cur = inp->mctx;

        const int64_t d_inner      = hparams.ssm_d_inner;
        const int64_t n_seqs       = ubatch.n_seqs;
        const int64_t head_k_dim   = hparams.ssm_d_state;
        const int64_t num_k_heads  = hparams.ssm_n_group;
        const int64_t num_v_heads  = hparams.ssm_dt_rank;
        const int64_t head_v_dim   = d_inner / num_v_heads;
        const int64_t n_seq_tokens = ubatch.n_seq_tokens;

        GGML_ASSERT(n_seqs != 0);
        GGML_ASSERT(ubatch.equal_seqs());
        GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

        auto [qkv_mixed, z] = build_qkvz(cur, il, loras_l);

        ggml_tensor * beta  = nullptr;
        ggml_tensor * alpha = nullptr;
        if (model.layers[il].ssm_beta_alpha_cat) {
            ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
            ggml_tensor * beta_2d  = ggml_view_2d(ctx0, ba, num_v_heads, n_seq_tokens * n_seqs, ba->nb[1], 0);
            ggml_tensor * alpha_2d = ggml_view_2d(ctx0, ba, num_v_heads, n_seq_tokens * n_seqs, ba->nb[1], ggml_row_size(ba->type, num_v_heads));
            if (loras_l.ssm_beta) {
                beta_2d = apply_loop_lora(ctx0, ggml_cont_2d(ctx0, beta_2d, num_v_heads, n_seq_tokens * n_seqs), cur, loras_l.ssm_beta, loras_l.extra_pass);
                beta    = ggml_reshape_4d(ctx0, beta_2d, 1, num_v_heads, n_seq_tokens, n_seqs);
            } else {
                beta = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                        ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
            }
            if (loras_l.ssm_alpha) {
                alpha_2d = apply_loop_lora(ctx0, ggml_cont_2d(ctx0, alpha_2d, num_v_heads, n_seq_tokens * n_seqs), cur, loras_l.ssm_alpha, loras_l.extra_pass);
                alpha    = ggml_reshape_3d(ctx0, alpha_2d, num_v_heads, n_seq_tokens, n_seqs);
            } else {
                alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                        ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
            }
        } else {
            beta  = build_lora_mm(model.layers[il].ssm_beta, cur);
            beta  = apply_loop_lora(ctx0, beta, cur, loras_l.ssm_beta, loras_l.extra_pass);
            beta  = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

            alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
            alpha = apply_loop_lora(ctx0, alpha, cur, loras_l.ssm_alpha, loras_l.extra_pass);
            alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
        }

        beta = ggml_sigmoid(ctx0, beta);
        ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
        ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
        ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);
        gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

        ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
        ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

        ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
        const int64_t conv_kernel_size = conv_kernel->ne[0];
        const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

        ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

        ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
        state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);

        ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
        ggml_tensor * conv_qkv_mix       = ggml_silu(ctx0, conv_output_proper);

        int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
        int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

        ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                ggml_row_size(conv_qkv_mix->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens, 0);
        ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                ggml_row_size(conv_qkv_mix->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));
        ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                ggml_row_size(conv_qkv_mix->type, head_v_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

        const float eps_norm = hparams.f_norm_rms_eps;
        q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
        k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

        ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

        ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

        ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);
        ggml_tensor * final_output  = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);

        cur = build_lora_mm(model.layers[il].ssm_out, final_output);
        cur = apply_loop_lora(ctx0, cur, final_output, loras_l.ssm_out, loras_l.extra_pass);
        cb(cur, "linear_attn_out", il);
        return cur;
    }

    ggml_tensor * build_layer_ffn(ggml_tensor * cur, int il, const layer_loop_loras & loras_l) {
        GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr);
        if (!loras_l.ffn_up && !loras_l.ffn_down) {
            return build_ffn(cur,
                model.layers[il].ffn_up,   nullptr,
                model.layers[il].ffn_gate, nullptr,
                model.layers[il].ffn_down, nullptr,
                nullptr,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        }

        ggml_tensor * up   = build_lora_mm(model.layers[il].ffn_up, cur);
        up = apply_loop_lora(ctx0, up, cur, loras_l.ffn_up, loras_l.extra_pass);
        ggml_tensor * gate = build_lora_mm(model.layers[il].ffn_gate, cur);
        ggml_tensor * act  = ggml_swiglu_split(ctx0, gate, up);
        ggml_tensor * out  = build_lora_mm(model.layers[il].ffn_down, act);
        out = apply_loop_lora(ctx0, out, act, loras_l.ffn_down, loras_l.extra_pass);
        return out;
    }
};

std::unique_ptr<llm_graph_context> llama_model_qwen35::build_loop_graph(const llm_graph_params & params) const {
    return std::make_unique<graph_loop>(params);
}
