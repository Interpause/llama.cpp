#pragma once

#include "common.h"
#include "llama.h"
#include "log.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

inline ggml_backend_dev_t server_mtmd_swap_resolve_device(const common_params & params) {
    if (!params.mmproj_use_gpu) {
        return nullptr;
    }
    if (params.mmproj_device != nullptr) {
        return params.mmproj_device;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    return dev ? dev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
}

inline bool server_mtmd_swap_validate(const common_params & params) {
    ggml_backend_dev_t mmdev = server_mtmd_swap_resolve_device(params);
    if (!mmdev || ggml_backend_buft_is_host(ggml_backend_dev_buffer_type(mmdev))) {
        LOG_ERR("mmproj-vram-swap requires a CUDA mmproj-device with VMM support (got %s)\n",
                mmdev ? ggml_backend_dev_name(mmdev) : "none/CPU");
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(mmdev);
    auto fn_supported = reg ? (bool (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_is_supported") : nullptr;
    if (!reg || ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_set_alloc_mode") == nullptr ||
            !fn_supported || !fn_supported(mmdev)) {
        LOG_ERR("mmproj-vram-swap requires a CUDA device with VMM support (device %s does not expose VMM swap)\n",
                ggml_backend_dev_name(mmdev));
        return false;
    }
    if (params.split_mode == LLAMA_SPLIT_MODE_ROW) {
        size_t n_gpus = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                n_gpus++;
            }
        }
        if (n_gpus > 1) {
            LOG_ERR("mmproj-vram-swap is not compatible with --split-mode row across multiple GPUs\n");
            return false;
        }
    }
    const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
    if (mcaps.gen_audio) {
        LOG_ERR("mmproj-vram-swap does not support audio generation models\n");
        return false;
    }
    return true;
}

struct server_mtmd_swap_guard {
    mtmd_context  * mctx      = nullptr;
    llama_model   * model_tgt = nullptr;
    llama_model   * model_dft = nullptr;
    bool            ok        = false;
    size_t          evicted_dft = 0;
    size_t          evicted_tgt = 0;

    server_mtmd_swap_guard(
            mtmd_context  * mctx,
            llama_model   * model_tgt,
            llama_context * ctx_tgt,
            llama_model   * model_dft,
            llama_context * ctx_dft,
            size_t          need_vram,
            size_t          margin_bytes) :
        mctx(mctx),
        model_tgt(model_tgt),
        model_dft(model_dft) {
        const int64_t t_start = ggml_time_us();

        if (ctx_tgt) {
            llama_synchronize(ctx_tgt);
        }
        if (ctx_dft && ctx_dft != ctx_tgt) {
            llama_synchronize(ctx_dft);
        }
        if (ctx_tgt) {
            llama_context_release_compute_buffers(ctx_tgt);
        }
        if (ctx_dft && ctx_dft != ctx_tgt) {
            llama_context_release_compute_buffers(ctx_dft);
        }

        ggml_backend_dev_t dev = mtmd_get_device(mctx);
        size_t free_before = 0;
        size_t total_mem   = 0;
        if (dev) {
            ggml_backend_dev_memory(dev, &free_before, &total_mem);
        }

        const size_t target = need_vram + margin_bytes;
        if (dev && free_before < target) {
            size_t deficit = target - free_before;
            if (model_dft) {
                evicted_dft = llama_model_vmm_evict(model_dft, dev, deficit);
                deficit = evicted_dft >= deficit ? 0 : deficit - evicted_dft;
            }
            if (deficit > 0 && model_tgt) {
                evicted_tgt = llama_model_vmm_evict(model_tgt, dev, deficit);
            }
        }

        size_t free_after = 0;
        if (dev) {
            ggml_backend_dev_memory(dev, &free_after, &total_mem);
        }

        const int64_t t_evict_end = ggml_time_us();
        ok = mtmd_vmm_restore(mctx);
        const int64_t t_restore_end = ggml_time_us();

        if (!ok) {
            LOG_ERR("[vmm-swap] failed to map mmproj weights (need %.1f MiB + margin %.1f MiB, free_before %.1f MiB, evicted dft=%.1f MiB tgt=%.1f MiB, free_after %.1f MiB)\n",
                    need_vram / (1024.0 * 1024.0),
                    margin_bytes / (1024.0 * 1024.0),
                    free_before / (1024.0 * 1024.0),
                    evicted_dft / (1024.0 * 1024.0),
                    evicted_tgt / (1024.0 * 1024.0),
                    free_after / (1024.0 * 1024.0));
        } else {
            LOG_INF("[vmm-swap] swap-in: need=%.1f MiB margin=%.1f MiB free_before=%.1f MiB evicted=(dft=%.1f,tgt=%.1f) MiB free_after=%.1f MiB evict=%.1f ms map=%.1f ms\n",
                    need_vram / (1024.0 * 1024.0),
                    margin_bytes / (1024.0 * 1024.0),
                    free_before / (1024.0 * 1024.0),
                    evicted_dft / (1024.0 * 1024.0),
                    evicted_tgt / (1024.0 * 1024.0),
                    free_after / (1024.0 * 1024.0),
                    (t_evict_end - t_start) / 1000.0,
                    (t_restore_end - t_evict_end) / 1000.0);
        }
    }

    ~server_mtmd_swap_guard() {
        const int64_t t_start = ggml_time_us();
        mtmd_vmm_evict(mctx);
        const int64_t t_evict_end = ggml_time_us();

        bool restored_dft = true;
        bool restored_tgt = true;
        if (model_dft && evicted_dft > 0) {
            restored_dft = llama_model_vmm_restore(model_dft);
        }
        if (model_tgt && evicted_tgt > 0) {
            restored_tgt = llama_model_vmm_restore(model_tgt);
        }
        const int64_t t_restore_end = ggml_time_us();

        if (!restored_dft || !restored_tgt) {
            LOG_ERR("[vmm-swap] FATAL: failed to restore LLM weights (dft=%s, tgt=%s)\n",
                    restored_dft ? "ok" : "FAILED",
                    restored_tgt ? "ok" : "FAILED");
            GGML_ABORT("failed to restore evicted LLM VMM weights");
        } else {
            LOG_INF("[vmm-swap] swap-out: mmproj_evict=%.1f ms llm_restore=%.1f ms (dft=%.1f,tgt=%.1f MiB)\n",
                    (t_evict_end - t_start) / 1000.0,
                    (t_restore_end - t_evict_end) / 1000.0,
                    evicted_dft / (1024.0 * 1024.0),
                    evicted_tgt / (1024.0 * 1024.0));
        }
    }

    server_mtmd_swap_guard(const server_mtmd_swap_guard &) = delete;
    server_mtmd_swap_guard & operator=(const server_mtmd_swap_guard &) = delete;
};

struct server_mtmd_swap_batch {
    int             slot_id = -1;
    mtmd::batch_ptr batch;
    size_t          first   = 0;
    size_t          last    = 0;
    bool            ok      = false;
    std::string     error;
};

inline bool server_mtmd_run_swap_encode(
        mtmd_context  * mctx,
        llama_model   * model_tgt,
        llama_context * ctx_tgt,
        llama_model   * model_dft,
        llama_context * ctx_dft,
        int32_t         margin_mib,
        std::vector<server_mtmd_swap_batch> & batches) {
    if (batches.empty()) {
        return true;
    }

    std::vector<mtmd_batch *> raw_batches;
    raw_batches.reserve(batches.size());
    for (auto & b : batches) {
        raw_batches.push_back(b.batch.get());
    }

    const size_t need_vram = mtmd_vmm_estimate_batches_vram(mctx, raw_batches.data(), raw_batches.size());
    const size_t margin_bytes = (size_t) margin_mib * 1024ull * 1024ull;

    server_mtmd_swap_guard guard(mctx, model_tgt, ctx_tgt, model_dft, ctx_dft, need_vram, margin_bytes);
    if (!guard.ok) {
        for (auto & b : batches) {
            b.ok = false;
            b.error = "out of VRAM while mapping mmproj weights";
        }
        return false;
    }

    bool all_ok = true;
    for (auto & b : batches) {
        int32_t res = mtmd_batch_encode(b.batch.get());
        if (res != 0) {
            b.ok = false;
            b.error = "failed to encode mtmd batch on GPU (no CPU fallback)";
            all_ok = false;
            LOG_ERR("[vmm-swap] slot %d: mtmd_batch_encode failed (res=%d)\n", b.slot_id, res);
        } else {
            b.ok = true;
        }
    }
    return all_ok;
}
