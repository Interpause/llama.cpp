#include "llama-loop-adapter.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-vocab.h"

#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace {

int64_t find_key_req(const gguf_context * ctx, const char * key) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) {
        throw std::runtime_error(format("loop adapter missing required metadata key '%s'", key));
    }
    return id;
}

uint32_t get_u32_req(const gguf_context * ctx, const char * key) {
    return gguf_get_val_u32(ctx, find_key_req(ctx, key));
}

float get_f32_req(const gguf_context * ctx, const char * key) {
    return gguf_get_val_f32(ctx, find_key_req(ctx, key));
}

std::string get_str_req(const gguf_context * ctx, const char * key) {
    return gguf_get_val_str(ctx, find_key_req(ctx, key));
}

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) {
        cap = std::min(cap, max_slot);
    }
    return std::max(0, std::min(idx, cap));
}

struct gguf_reader_helper {
    gguf_context * ctx_gguf = nullptr;
    ggml_context * ctx_meta = nullptr;
    llama_file     file;
    size_t         data_offset = 0;

    gguf_reader_helper(const char * path, gguf_context * gguf, ggml_context * meta)
        : ctx_gguf(gguf), ctx_meta(meta), file(path, "rb") {
        data_offset = gguf_get_data_offset(ctx_gguf);
    }

    ggml_tensor * find_meta(const std::string & name) const {
        return ggml_get_tensor(ctx_meta, name.c_str());
    }

    bool read_f32(const std::string & name, std::vector<float> & out, ggml_tensor ** meta_out = nullptr) {
        ggml_tensor * t = find_meta(name);
        if (!t) {
            return false;
        }
        if (t->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("loop adapter tensor '%s' must be F32", name.c_str()));
        }
        const int64_t tid = gguf_find_tensor(ctx_gguf, name.c_str());
        if (tid < 0) {
            throw std::runtime_error(format("loop adapter missing tensor offset for '%s'", name.c_str()));
        }
        const size_t nbytes = ggml_nbytes(t);
        out.resize(nbytes / sizeof(float));
        file.seek(data_offset + gguf_get_tensor_offset(ctx_gguf, tid), SEEK_SET);
        file.read_raw(out.data(), nbytes);
        if (meta_out) {
            *meta_out = t;
        }
        return true;
    }

    void read_f32_req(const std::string & name, std::vector<float> & out, ggml_tensor ** meta_out = nullptr) {
        if (!read_f32(name, out, meta_out)) {
            throw std::runtime_error(format("loop adapter missing required tensor '%s'", name.c_str()));
        }
    }
};

struct staged_tensor {
    ggml_tensor *      dev = nullptr;
    std::vector<float> data;
};

} // namespace

llama_loop_adapter_meta llama_loop_adapter_read_meta(const char * path) {
    gguf_init_params gp = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };
    gguf_context_ptr ctx_gguf(gguf_init_from_file(path, gp));
    if (!ctx_gguf) {
        throw std::runtime_error(format("failed to open loop adapter GGUF '%s'", path));
    }

    const std::string gtype = get_str_req(ctx_gguf.get(), "general.type");
    const std::string atype = get_str_req(ctx_gguf.get(), "adapter.type");
    if (gtype != "adapter" || atype != "loop") {
        throw std::runtime_error(format("'%s' is not a loop adapter GGUF (general.type=%s, adapter.type=%s)",
            path, gtype.c_str(), atype.c_str()));
    }

    llama_loop_adapter_meta m;
    m.arch             = get_str_req(ctx_gguf.get(), "loop.arch");
    m.mode             = get_str_req(ctx_gguf.get(), "loop.mode");
    m.core_start       = get_u32_req(ctx_gguf.get(), "loop.core_start");
    m.core_end         = get_u32_req(ctx_gguf.get(), "loop.core_end");
    m.coda_lora_layers = get_u32_req(ctx_gguf.get(), "loop.coda_lora_layers");
    m.entry_rank       = get_u32_req(ctx_gguf.get(), "loop.entry_rank");
    m.mixer_rank       = get_u32_req(ctx_gguf.get(), "loop.mixer_rank");
    m.lora_rank        = get_u32_req(ctx_gguf.get(), "loop.lora_rank");
    m.lora_alpha       = get_f32_req(ctx_gguf.get(), "loop.lora_alpha");
    m.coda_lora_rank   = get_u32_req(ctx_gguf.get(), "loop.coda_lora_rank");
    m.max_passes       = get_u32_req(ctx_gguf.get(), "loop.max_passes");
    m.t_max            = get_u32_req(ctx_gguf.get(), "loop.t_max");

    const int64_t k_dp = gguf_find_key(ctx_gguf.get(), "loop.default_passes");
    if (k_dp >= 0) {
        m.default_passes = gguf_get_val_u32(ctx_gguf.get(), k_dp);
    }
    const int64_t k_om = gguf_find_key(ctx_gguf.get(), "loop.default_cd_omega");
    if (k_om >= 0) {
        m.default_cd_omega = gguf_get_val_f32(ctx_gguf.get(), k_om);
    }
    const int64_t k_rf = gguf_find_key(ctx_gguf.get(), "loop.default_cd_ref");
    if (k_rf >= 0) {
        const std::string ref_str = gguf_get_val_str(ctx_gguf.get(), k_rf);
        m.default_cd_ref = (ref_str == "first") ? LLAMA_LOOP_CD_REF_FIRST : LLAMA_LOOP_CD_REF_PREV;
    }

    return m;
}

std::unique_ptr<llama_loop_adapter> llama_loop_adapter_load(
        const char * path,
        const llama_loop_adapter_meta & meta,
        uint32_t n_passes,
        float cd_omega,
        llama_loop_cd_ref cd_ref,
        bool cd_think_only,
        const llama_vocab & vocab,
        ggml_backend_dev_t dev,
        bool no_alloc) {
    GGML_ASSERT(n_passes >= 2);
    const uint32_t n_extra = n_passes - 1;
    const uint32_t n_core  = meta.core_end - meta.core_start;
    const int      max_slot = meta.t_max >= 2 ? (int) meta.t_max - 2 : -1;

    ggml_context * ctx_meta_raw = nullptr;
    gguf_init_params gp = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ &ctx_meta_raw,
    };
    gguf_context_ptr ctx_gguf(gguf_init_from_file(path, gp));
    ggml_context_ptr ctx_meta(ctx_meta_raw);
    if (!ctx_gguf || !ctx_meta) {
        throw std::runtime_error(format("failed to load loop adapter GGUF '%s'", path));
    }

    auto adapter = std::make_unique<llama_loop_adapter>();
    adapter->meta          = meta;
    adapter->n_passes      = n_passes;
    adapter->cd_omega      = cd_omega;
    adapter->cd_ref        = cd_ref;
    adapter->cd_think_only = cd_think_only;
    adapter->tok_think_start = vocab.text_to_token("<think>");
    adapter->tok_think_end   = vocab.text_to_token("</think>");
    adapter->core.resize(n_core);
    adapter->coda.resize(meta.coda_lora_layers);

    // Worst-case tensor count: entry (4 + 2*n_extra) + core*(3 + 2*n_extra + 6*(2 + n_extra)) + coda*(6*2)
    const size_t n_tensors_est = 32 + n_extra * 4 + n_core * (32 + n_extra * 10) + meta.coda_lora_layers * 16;
    ggml_init_params cp = {
        /*.mem_size   =*/ ggml_tensor_overhead() * n_tensors_est,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    adapter->ctx_dev.reset(ggml_init(cp));
    if (!adapter->ctx_dev) {
        throw std::runtime_error("failed to allocate ggml context for loop adapter");
    }

    gguf_reader_helper reader(path, ctx_gguf.get(), ctx_meta.get());
    std::vector<staged_tensor> staged;
    staged.reserve(n_tensors_est);

    auto stage_1d = [&](const std::string & name, std::vector<float> && vals) -> ggml_tensor * {
        ggml_tensor * t = ggml_new_tensor_1d(adapter->ctx_dev.get(), GGML_TYPE_F32, (int64_t) vals.size());
        ggml_set_name(t, name.c_str());
        staged.push_back({ t, std::move(vals) });
        return t;
    };

    auto stage_direct = [&](const std::string & gname) -> ggml_tensor * {
        ggml_tensor * tm = nullptr;
        std::vector<float> vals;
        if (no_alloc) {
            tm = reader.find_meta(gname);
            if (!tm) {
                throw std::runtime_error(format("loop adapter missing required tensor '%s'", gname.c_str()));
            }
            ggml_tensor * t = ggml_dup_tensor(adapter->ctx_dev.get(), tm);
            ggml_set_name(t, gname.c_str());
            return t;
        }
        reader.read_f32_req(gname, vals, &tm);
        ggml_tensor * t = ggml_dup_tensor(adapter->ctx_dev.get(), tm);
        ggml_set_name(t, gname.c_str());
        staged.push_back({ t, std::move(vals) });
        return t;
    };

    auto fold_gate_vec = [&](const std::string & base_name, const std::string & pass_name, const std::string & rem_name,
                             bool apply_tanh, const std::string & out_prefix, std::vector<ggml_tensor *> & out_vec) {
        out_vec.resize(n_extra);
        if (no_alloc) {
            ggml_tensor * bm = reader.find_meta(base_name);
            if (!bm) {
                throw std::runtime_error(format("loop adapter missing required tensor '%s'", base_name.c_str()));
            }
            for (uint32_t e = 0; e < n_extra; ++e) {
                ggml_tensor * t = ggml_new_tensor_1d(adapter->ctx_dev.get(), GGML_TYPE_F32, bm->ne[0]);
                ggml_set_name(t, format("%s.%u", out_prefix.c_str(), e).c_str());
                out_vec[e] = t;
            }
            return;
        }
        std::vector<float> v_base, v_pass, v_rem;
        ggml_tensor * tm_base = nullptr;
        ggml_tensor * tm_pass = nullptr;
        reader.read_f32_req(base_name, v_base, &tm_base);
        const bool has_pass = reader.read_f32(pass_name, v_pass, &tm_pass) && reader.read_f32(rem_name, v_rem);
        const int64_t dim = tm_base->ne[0];
        const int n_slots = has_pass ? (int) tm_pass->ne[1] : 0;

        for (uint32_t e = 0; e < n_extra; ++e) {
            std::vector<float> eff(dim);
            const int p = (int) e + 1;
            const int pi = has_pass ? clamp_slot((int) e, n_slots, max_slot) : 0;
            const int ri = has_pass ? clamp_slot((int) n_passes - 1 - p, n_slots, max_slot) : 0;
            for (int64_t d = 0; d < dim; ++d) {
                float v = v_base[d];
                if (has_pass) {
                    v += v_pass[(size_t) pi * dim + d] + v_rem[(size_t) ri * dim + d];
                }
                eff[d] = apply_tanh ? std::tanh(v) : v;
            }
            out_vec[e] = stage_1d(format("%s.%u", out_prefix.c_str(), e), std::move(eff));
        }
    };

    auto load_core_lora = [&](const std::string & prefix, llama_loop_lora_site & site) {
        const std::string na = prefix + ".a";
        const std::string nb = prefix + ".b";
        if (!reader.find_meta(na)) {
            return;
        }
        site.lora_a = stage_direct(na);
        site.lora_b = stage_direct(nb);

        const int64_t rank = site.lora_a->ne[1];
        const float scale  = (rank > 0 && meta.lora_alpha > 0.0f) ? (meta.lora_alpha / (float) rank) : 1.0f;
        site.gate_eff.resize(n_extra);

        if (no_alloc) {
            for (uint32_t e = 0; e < n_extra; ++e) {
                ggml_tensor * t = ggml_new_tensor_1d(adapter->ctx_dev.get(), GGML_TYPE_F32, rank);
                ggml_set_name(t, format("%s.g.%u", prefix.c_str(), e).c_str());
                site.gate_eff[e] = t;
            }
            return;
        }

        std::vector<float> v_pd, v_rd;
        ggml_tensor * tm_pd = nullptr;
        const bool has_gates = reader.read_f32(prefix + ".pd", v_pd, &tm_pd) && reader.read_f32(prefix + ".rd", v_rd);
        const int n_slots = has_gates ? (int) tm_pd->ne[1] : 0;

        for (uint32_t e = 0; e < n_extra; ++e) {
            std::vector<float> gate(rank, scale);
            if (has_gates) {
                const int p  = (int) e + 1;
                const int pi = clamp_slot((int) e, n_slots, max_slot);
                const int ri = clamp_slot((int) n_passes - 1 - p, n_slots, max_slot);
                for (int64_t r = 0; r < rank; ++r) {
                    gate[r] = scale * (1.0f + v_pd[(size_t) pi * rank + r] + v_rd[(size_t) ri * rank + r]);
                }
            }
            site.gate_eff[e] = stage_1d(format("%s.g.%u", prefix.c_str(), e), std::move(gate));
        }
    };

    auto load_coda_lora = [&](const std::string & prefix, llama_loop_lora_site & site) {
        const std::string na = prefix + ".a";
        const std::string nb = prefix + ".b";
        if (!reader.find_meta(na)) {
            return;
        }
        site.lora_a = stage_direct(na);
        site.lora_b = stage_direct(nb);
        const int64_t rank = site.lora_a->ne[1];
        site.coda_scale = (rank > 0 && meta.lora_alpha > 0.0f) ? (meta.lora_alpha / (float) rank) : 1.0f;
    };

    // WorkspaceEntry
    adapter->entry.norm_s  = stage_direct("loop.entry.norm_s");
    adapter->entry.norm_a  = stage_direct("loop.entry.norm_a");
    adapter->entry.entry_a = stage_direct("loop.entry.entry_a");
    adapter->entry.entry_b = stage_direct("loop.entry.entry_b");
    fold_gate_vec("loop.entry.g_state_base", "loop.entry.g_state_pass", "loop.entry.g_state_rem",
                  /*apply_tanh=*/ true,  "loop.entry.gs", adapter->entry.gs_eff);
    fold_gate_vec("loop.entry.g_mix_base",   "loop.entry.g_mix_pass",   "loop.entry.g_mix_rem",
                  /*apply_tanh=*/ false, "loop.entry.gm", adapter->entry.gm_eff);

    // Core steps (CrossPassMixer + pass-gated LoRAs)
    for (uint32_t i = 0; i < n_core; ++i) {
        auto & step = adapter->core[i];
        const std::string pfx = format("loop.core.%u", i);
        step.mix_norm = stage_direct(pfx + ".mix.norm");
        step.mix_a    = stage_direct(pfx + ".mix.mix_a");
        step.mix_b    = stage_direct(pfx + ".mix.mix_b");
        fold_gate_vec(pfx + ".mix.gamma",       pfx + ".mix.gamma_pass",  pfx + ".mix.gamma_rem",
                      /*apply_tanh=*/ false, pfx + ".mix.g",  step.g_eff);
        fold_gate_vec(pfx + ".mix.delta_kappa", pfx + ".mix.dkappa_pass", pfx + ".mix.dkappa_rem",
                      /*apply_tanh=*/ false, pfx + ".mix.dk", step.dk_eff);

        load_core_lora(pfx + ".attn_qkv",  step.attn_qkv);
        load_core_lora(pfx + ".ssm_alpha", step.ssm_alpha);
        load_core_lora(pfx + ".ssm_beta",  step.ssm_beta);
        load_core_lora(pfx + ".ssm_out",   step.ssm_out);
        load_core_lora(pfx + ".attn_q",    step.attn_q);
        load_core_lora(pfx + ".attn_k",    step.attn_k);
        load_core_lora(pfx + ".attn_v",    step.attn_v);
        load_core_lora(pfx + ".attn_o",    step.attn_o);
        load_core_lora(pfx + ".ffn_up",    step.ffn_up);
        load_core_lora(pfx + ".ffn_down",  step.ffn_down);
    }

    // Coda LoRAs (ungated, applied when T > 1)
    for (uint32_t i = 0; i < meta.coda_lora_layers; ++i) {
        auto & step = adapter->coda[i];
        const std::string pfx = format("loop.coda.%u", i);
        load_coda_lora(pfx + ".attn_qkv",  step.attn_qkv);
        load_coda_lora(pfx + ".ssm_alpha", step.ssm_alpha);
        load_coda_lora(pfx + ".ssm_beta",  step.ssm_beta);
        load_coda_lora(pfx + ".ssm_out",   step.ssm_out);
        load_coda_lora(pfx + ".attn_q",    step.attn_q);
        load_coda_lora(pfx + ".attn_k",    step.attn_k);
        load_coda_lora(pfx + ".attn_v",    step.attn_v);
        load_coda_lora(pfx + ".attn_o",    step.attn_o);
        load_coda_lora(pfx + ".ffn_up",    step.ffn_up);
        load_coda_lora(pfx + ".ffn_down",  step.ffn_down);
    }

    if (!no_alloc) {
        ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
        adapter->buf_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(adapter->ctx_dev.get(), buft));
        if (!adapter->buf_dev) {
            throw std::runtime_error("failed to allocate backend buffer for loop adapter");
        }
        ggml_backend_buffer_set_usage(adapter->buf_dev.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (const auto & s : staged) {
            GGML_ASSERT(s.data.size() * sizeof(float) == ggml_nbytes(s.dev));
            ggml_backend_tensor_set(s.dev, s.data.data(), 0, ggml_nbytes(s.dev));
        }

        LLAMA_LOG_INFO("%s: loaded loop adapter '%s' (core=[%u,%u), coda_loras=%u, T=%u, omega=%.3f, ref=%s, think_only=%d, think_ids=[%d,%d], %.2f MiB on %s)\n",
            __func__, path, meta.core_start, meta.core_end, meta.coda_lora_layers,
            n_passes, cd_omega,
            cd_ref == LLAMA_LOOP_CD_REF_FIRST ? "first" : "prev",
            (int) cd_think_only, (int) adapter->tok_think_start, (int) adapter->tok_think_end,
            ggml_backend_buffer_get_size(adapter->buf_dev.get()) / (1024.0 * 1024.0),
            ggml_backend_buft_name(buft));
    }

    return adapter;
}

//
// llama_loop_think_tracker
//

llama_loop_think_tracker::llama_loop_think_tracker(llama_token tok_start, llama_token tok_end, bool think_only)
    : tok_start(tok_start), tok_end(tok_end), think_only(think_only) {}

bool llama_loop_think_tracker::state_before(const std::map<llama_pos, bool> & tr, llama_pos pos) const {
    auto it = tr.lower_bound(pos);
    if (it == tr.begin()) {
        return false;
    }
    --it;
    return it->second;
}

void llama_loop_think_tracker::fill_mask(const llama_ubatch * ubatch, float * dst, int64_t n_tokens) {
    if (!think_only) {
        for (int64_t i = 0; i < n_tokens; ++i) {
            dst[i] = 1.0f;
        }
        return;
    }

    // Reserve dummy batch or vision embedding batch: mask 0, do not mutate sequence state.
    if (!ubatch || !ubatch->token || !ubatch->pos || !ubatch->seq_id || !ubatch->n_seq_id ||
        tok_start == LLAMA_TOKEN_NULL || tok_end == LLAMA_TOKEN_NULL) {
        for (int64_t i = 0; i < n_tokens; ++i) {
            dst[i] = 0.0f;
        }
        return;
    }

    const int64_t nt = std::min<int64_t>(n_tokens, ubatch->n_tokens);
    for (int64_t i = 0; i < nt; ++i) {
        const llama_token tok = ubatch->token[i];
        const llama_pos   pos = ubatch->pos[i];
        const int32_t     ns  = ubatch->n_seq_id[i];
        const llama_seq_id sid0 = ns > 0 ? ubatch->seq_id[i][0] : 0;

        const bool prev = state_before(seq_transitions[sid0], pos);
        bool active = prev;

        if (tok == tok_start) {
            active = true;
            for (int32_t s = 0; s < ns; ++s) {
                seq_transitions[ubatch->seq_id[i][s]][pos] = true;
            }
        } else if (tok == tok_end) {
            active = false;
            for (int32_t s = 0; s < ns; ++s) {
                seq_transitions[ubatch->seq_id[i][s]][pos] = false;
            }
        } else {
            for (int32_t s = 0; s < ns; ++s) {
                auto it_seq = seq_transitions.find(ubatch->seq_id[i][s]);
                if (it_seq != seq_transitions.end()) {
                    it_seq->second.erase(pos);
                }
            }
        }

        dst[i] = active ? 1.0f : 0.0f;
    }
    for (int64_t i = nt; i < n_tokens; ++i) {
        dst[i] = 0.0f;
    }
}

void llama_loop_think_tracker::on_clear() {
    seq_transitions.clear();
}

void llama_loop_think_tracker::on_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    auto rm_range = [&](std::map<llama_pos, bool> & tr) {
        if (p0 < 0 && p1 < 0) {
            tr.clear();
            return;
        }
        auto it_lo = p0 < 0 ? tr.begin() : tr.lower_bound(p0);
        auto it_hi = p1 < 0 ? tr.end()   : tr.lower_bound(p1);
        tr.erase(it_lo, it_hi);
    };

    if (seq_id < 0) {
        for (auto & kv : seq_transitions) {
            rm_range(kv.second);
        }
    } else {
        auto it = seq_transitions.find(seq_id);
        if (it != seq_transitions.end()) {
            rm_range(it->second);
        }
    }
}

void llama_loop_think_tracker::on_seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (seq_id_src == seq_id_dst) {
        return;
    }
    auto & dst_tr = seq_transitions[seq_id_dst];
    on_seq_rm(seq_id_dst, p0, p1);

    auto it_src = seq_transitions.find(seq_id_src);
    if (it_src == seq_transitions.end()) {
        return;
    }
    const auto & src_tr = it_src->second;
    auto it_lo = p0 < 0 ? src_tr.begin() : src_tr.lower_bound(p0);
    auto it_hi = p1 < 0 ? src_tr.end()   : src_tr.lower_bound(p1);
    for (auto it = it_lo; it != it_hi; ++it) {
        dst_tr[it->first] = it->second;
    }
    if (p0 > 0) {
        const bool entering = state_before(src_tr, p0);
        if (entering != state_before(dst_tr, p0)) {
            dst_tr[p0 - 1] = entering;
        }
    }
}

void llama_loop_think_tracker::on_seq_keep(llama_seq_id seq_id) {
    for (auto it = seq_transitions.begin(); it != seq_transitions.end(); ) {
        if (it->first != seq_id) {
            it = seq_transitions.erase(it);
        } else {
            ++it;
        }
    }
}

void llama_loop_think_tracker::on_seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) {
    if (delta == 0) {
        return;
    }
    auto shift_map = [&](std::map<llama_pos, bool> & tr) {
        std::map<llama_pos, bool> next;
        for (const auto & kv : tr) {
            const llama_pos pos = kv.first;
            const bool in_range = (p0 < 0 || pos >= p0) && (p1 < 0 || pos < p1);
            const llama_pos np  = in_range ? pos + delta : pos;
            if (np >= 0) {
                next[np] = kv.second;
            }
        }
        tr.swap(next);
    };
    if (seq_id < 0) {
        for (auto & kv : seq_transitions) {
            shift_map(kv.second);
        }
    } else {
        auto it = seq_transitions.find(seq_id);
        if (it != seq_transitions.end()) {
            shift_map(it->second);
        }
    }
}

void llama_loop_think_tracker::on_seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (d <= 1) {
        return;
    }
    auto div_map = [&](std::map<llama_pos, bool> & tr) {
        std::map<llama_pos, bool> next;
        for (const auto & kv : tr) {
            const llama_pos pos = kv.first;
            const bool in_range = (p0 < 0 || pos >= p0) && (p1 < 0 || pos < p1);
            next[in_range ? pos / d : pos] = kv.second;
        }
        tr.swap(next);
    };
    if (seq_id < 0) {
        for (auto & kv : seq_transitions) {
            div_map(kv.second);
        }
    } else {
        auto it = seq_transitions.find(seq_id);
        if (it != seq_transitions.end()) {
            div_map(it->second);
        }
    }
}

//
// llm_graph_input_loop_cd
//

void llm_graph_input_loop_cd::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(mask != nullptr);
    const int64_t n_tokens = mask->ne[1];
    std::vector<float> buf((size_t) n_tokens, think_only ? 0.0f : 1.0f);
    if (tracker) {
        tracker->fill_mask(ubatch, buf.data(), n_tokens);
    }
    ggml_backend_tensor_set(mask, buf.data(), 0, buf.size() * sizeof(float));
}

bool llm_graph_input_loop_cd::can_reuse(const llm_graph_params & params) {
    return mask != nullptr && params.ubatch.n_tokens == mask->ne[1];
}
