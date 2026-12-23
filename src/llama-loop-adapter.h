#pragma once

#include "llama.h"
#include "llama-graph.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_vocab;

struct llama_loop_adapter_meta {
    std::string arch;
    std::string mode;

    uint32_t core_start       = 0;
    uint32_t core_end         = 0;
    uint32_t coda_lora_layers = 0;

    uint32_t entry_rank     = 0;
    uint32_t mixer_rank     = 0;
    uint32_t lora_rank      = 0;
    float    lora_alpha     = 0.0f;
    uint32_t coda_lora_rank = 0;

    uint32_t max_passes       = 0;
    uint32_t t_max            = 0;
    uint32_t default_passes   = 3;
    float    default_cd_omega = 0.15f;
    llama_loop_cd_ref default_cd_ref = LLAMA_LOOP_CD_REF_PREV;
};

struct llama_loop_lora_site {
    ggml_tensor * lora_a = nullptr; // [in_dim, rank] F32
    ggml_tensor * lora_b = nullptr; // [rank, out_dim] F32
    // Pre-folded (alpha / rank) * (1 + pass_delta[pi] + rem_delta[ri]) per extra pass e = 0 .. T - 2.
    // Empty for ungated coda LoRAs, which use coda_scale instead.
    std::vector<ggml_tensor *> gate_eff;
    float coda_scale = 0.0f;
};

struct llama_loop_entry {
    ggml_tensor * norm_s  = nullptr; // [n_embd]
    ggml_tensor * norm_a  = nullptr; // [n_embd]
    ggml_tensor * entry_a = nullptr; // [2 * n_embd, entry_rank]
    ggml_tensor * entry_b = nullptr; // [entry_rank, n_embd]
    // Pre-folded per extra pass e = 0 .. T - 2:
    // gs_eff[e] = tanh(g_state_base + g_state_pass[pi] + g_state_rem[ri])
    // gm_eff[e] = g_mix_base + g_mix_pass[pi] + g_mix_rem[ri]
    std::vector<ggml_tensor *> gs_eff;
    std::vector<ggml_tensor *> gm_eff;
};

struct llama_loop_core_step {
    ggml_tensor * mix_norm = nullptr; // [n_embd]
    ggml_tensor * mix_a    = nullptr; // [n_embd, mixer_rank]
    ggml_tensor * mix_b    = nullptr; // [mixer_rank, n_embd]
    // Pre-folded per extra pass e = 0 .. T - 2:
    // g_eff[e]  = gamma + gamma_pass[pi] + gamma_rem[ri]
    // dk_eff[e] = delta_kappa + dkappa_pass[pi] + dkappa_rem[ri]
    std::vector<ggml_tensor *> g_eff;
    std::vector<ggml_tensor *> dk_eff;

    // GDN (linear_attn) sites
    llama_loop_lora_site attn_qkv;
    llama_loop_lora_site ssm_alpha;
    llama_loop_lora_site ssm_beta;
    llama_loop_lora_site ssm_out;

    // Full-attention sites
    llama_loop_lora_site attn_q;
    llama_loop_lora_site attn_k;
    llama_loop_lora_site attn_v;
    llama_loop_lora_site attn_o;

    // MLP sites
    llama_loop_lora_site ffn_up;
    llama_loop_lora_site ffn_down;
};

struct llama_loop_coda_step {
    llama_loop_lora_site attn_qkv;
    llama_loop_lora_site ssm_alpha;
    llama_loop_lora_site ssm_beta;
    llama_loop_lora_site ssm_out;

    llama_loop_lora_site attn_q;
    llama_loop_lora_site attn_k;
    llama_loop_lora_site attn_v;
    llama_loop_lora_site attn_o;

    llama_loop_lora_site ffn_up;
    llama_loop_lora_site ffn_down;
};

struct llama_loop_adapter {
    llama_loop_adapter_meta meta;

    uint32_t          n_passes      = 1;
    float             cd_omega      = 0.0f;
    llama_loop_cd_ref cd_ref        = LLAMA_LOOP_CD_REF_PREV;
    bool              cd_think_only = true;

    llama_token tok_think_start = LLAMA_TOKEN_NULL;
    llama_token tok_think_end   = LLAMA_TOKEN_NULL;

    llama_loop_entry                  entry;
    std::vector<llama_loop_core_step> core; // size = core_end - core_start
    std::vector<llama_loop_coda_step> coda; // size = coda_lora_layers

    ggml_context_ptr        ctx_dev;
    ggml_backend_buffer_ptr buf_dev;

    bool has_loop_cd() const {
        return n_passes >= 2 && cd_omega != 0.0f;
    }
};

// Reads loop adapter GGUF metadata without loading tensor payloads.
llama_loop_adapter_meta llama_loop_adapter_read_meta(const char * path);

// Loads loop adapter tensors onto dev (or CPU if dev == nullptr) and pre-folds per-pass gates.
std::unique_ptr<llama_loop_adapter> llama_loop_adapter_load(
        const char * path,
        const llama_loop_adapter_meta & meta,
        uint32_t n_passes,
        float cd_omega,
        llama_loop_cd_ref cd_ref,
        bool cd_think_only,
        const llama_vocab & vocab,
        ggml_backend_dev_t dev,
        bool no_alloc);

// Per-sequence <think>...</think> state tracker synchronized with memory rollback/copy ops.
class llama_loop_think_tracker {
public:
    llama_loop_think_tracker(llama_token tok_start, llama_token tok_end, bool think_only);

    void fill_mask(const llama_ubatch * ubatch, float * dst, int64_t n_tokens);

    void on_clear();
    void on_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1);
    void on_seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1);
    void on_seq_keep(llama_seq_id seq_id);
    void on_seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta);
    void on_seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d);

private:
    bool state_before(const std::map<llama_pos, bool> & tr, llama_pos pos) const;

    llama_token tok_start  = LLAMA_TOKEN_NULL;
    llama_token tok_end    = LLAMA_TOKEN_NULL;
    bool        think_only = true;

    // Per sequence: sparse map of pos -> thinking state after token at pos.
    std::unordered_map<llama_seq_id, std::map<llama_pos, bool>> seq_transitions;
};

// CUDA-Graph-safe per-token LoopCD mask input ([1, n_tokens] F32).
class llm_graph_input_loop_cd : public llm_graph_input_i {
public:
    llm_graph_input_loop_cd(llama_loop_think_tracker * tracker, bool think_only)
        : tracker(tracker), think_only(think_only) {}
    virtual ~llm_graph_input_loop_cd() = default;

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * mask = nullptr; // F32 [1, n_tokens]

    llama_loop_think_tracker * tracker = nullptr;
    bool think_only = true;
};
