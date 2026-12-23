#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static ggml_cgraph * build_test_graph(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, ggml_tensor ** out) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * c = ggml_add(ctx, a, b);
    ggml_set_output(c);
    ggml_build_forward_expand(gf, c);
    *out = c;
    return gf;
}

static bool test_gallocr_release_standalone() {
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    ggml_gallocr_t galloc = ggml_gallocr_new(buft);

    const size_t n_elem = 1024;
    std::vector<float> a_data(n_elem, 1.5f);
    std::vector<float> b_data(n_elem, 2.5f);
    std::vector<float> out_data(n_elem, 0.0f);

    ggml_init_params wparams = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context * wctx = ggml_init(wparams);
    ggml_tensor * a = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, n_elem);
    ggml_tensor * b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, n_elem);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);
    ggml_backend_tensor_set(a, a_data.data(), 0, n_elem * sizeof(float));
    ggml_backend_tensor_set(b, b_data.data(), 0, n_elem * sizeof(float));

    ggml_backend_t cpu = ggml_backend_cpu_init();
    for (int iter = 0; iter < 2; iter++) {
        ggml_init_params gparams = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gparams);
        ggml_tensor * out = nullptr;
        ggml_cgraph * gf = build_test_graph(gctx, a, b, &out);

        if (!ggml_gallocr_reserve(galloc, gf) || !ggml_gallocr_alloc_graph(galloc, gf)) {
            fprintf(stderr, "FAIL: standalone gallocr reserve/alloc failed on iter %d\n", iter);
            return false;
        }
        if (ggml_backend_graph_compute(cpu, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "FAIL: compute failed on iter %d\n", iter);
            return false;
        }
        ggml_backend_tensor_get(out, out_data.data(), 0, n_elem * sizeof(float));
        for (size_t i = 0; i < n_elem; i++) {
            if (std::fabs(out_data[i] - 4.0f) > 1e-5f) {
                fprintf(stderr, "FAIL: wrong output on iter %d at %zu: %f\n", iter, i, out_data[i]);
                return false;
            }
        }
        ggml_free(gctx);

        ggml_gallocr_release_buffers(galloc);
        if (ggml_gallocr_can_reuse(galloc)) {
            fprintf(stderr, "FAIL: can_reuse should be false after release on iter %d\n", iter);
            return false;
        }
    }

    ggml_backend_free(cpu);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_gallocr_free(galloc);
    return true;
}

static bool test_sched_release_shared() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

    ggml_backend_sched_t parent = ggml_backend_sched_new(&cpu, &buft, 1, 64, false, false);
    ggml_backend_sched_t child  = ggml_backend_sched_new_child(parent, &cpu, &buft, 1, 64, false, false);

    const size_t n_elem = 2048;
    std::vector<float> a_data(n_elem, 3.0f);
    std::vector<float> b_data(n_elem, 4.0f);
    std::vector<float> out_data(n_elem, 0.0f);

    ggml_init_params wparams = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context * wctx = ggml_init(wparams);
    ggml_tensor * a = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, n_elem);
    ggml_tensor * b = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, n_elem);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);
    ggml_backend_tensor_set(a, a_data.data(), 0, n_elem * sizeof(float));
    ggml_backend_tensor_set(b, b_data.data(), 0, n_elem * sizeof(float));

    for (int iter = 0; iter < 2; iter++) {
        ggml_init_params gparams = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gparams);
        ggml_tensor * out = nullptr;
        ggml_cgraph * gf = build_test_graph(gctx, a, b, &out);

        if (!ggml_backend_sched_reserve(parent, gf)) {
            fprintf(stderr, "FAIL: parent sched reserve failed on iter %d\n", iter);
            return false;
        }
        if (!ggml_backend_sched_alloc_graph(parent, gf) || ggml_backend_sched_graph_compute(parent, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "FAIL: parent sched compute failed on iter %d\n", iter);
            return false;
        }
        ggml_backend_tensor_get(out, out_data.data(), 0, n_elem * sizeof(float));
        if (std::fabs(out_data[0] - 7.0f) > 1e-5f) {
            fprintf(stderr, "FAIL: parent output mismatch on iter %d\n", iter);
            return false;
        }
        ggml_free(gctx);

        gctx = ggml_init(gparams);
        gf = build_test_graph(gctx, a, b, &out);
        if (!ggml_backend_sched_reserve(child, gf) || !ggml_backend_sched_alloc_graph(child, gf) ||
                ggml_backend_sched_graph_compute(child, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "FAIL: child sched compute failed on iter %d\n", iter);
            return false;
        }
        ggml_free(gctx);

        ggml_backend_sched_release_buffers(parent);
        ggml_backend_sched_reset(child);
        if (ggml_backend_sched_can_reuse(parent) || ggml_backend_sched_can_reuse(child)) {
            fprintf(stderr, "FAIL: sched can_reuse should be false after release on iter %d\n", iter);
            return false;
        }
        if (ggml_backend_sched_get_buffer_size(parent, cpu) != 0) {
            fprintf(stderr, "FAIL: parent buffer size should be 0 after release on iter %d\n", iter);
            return false;
        }
    }

    ggml_backend_sched_free(child);
    ggml_backend_sched_free(parent);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(cpu);
    return true;
}

static bool test_cuda_vmm_swap() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        printf("SKIP: no GPU device available\n");
        return true;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) {
        printf("SKIP: GPU device has no registry\n");
        return true;
    }

    auto fn_set_mode  = (void (*)(int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_set_alloc_mode");
    auto fn_evict     = (size_t (*)(ggml_backend_buffer_t, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_evict");
    auto fn_restore   = (bool (*)(ggml_backend_buffer_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_restore");
    auto fn_evicted   = (size_t (*)(ggml_backend_buffer_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_evicted_bytes");
    auto fn_supported = (bool (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_is_supported");
    auto fn_pool_rel  = (void (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pool_release");

    if (!fn_set_mode || !fn_evict || !fn_restore || !fn_evicted || !fn_supported || !fn_supported(dev)) {
        printf("SKIP: CUDA VMM swap procs not available on %s\n", ggml_backend_dev_name(dev));
        return true;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    const size_t n_bytes_mapped = 128ull * 1024 * 1024;
    const size_t n_u32_mapped = n_bytes_mapped / sizeof(uint32_t);
    const size_t chunk_64m = 64ull * 1024 * 1024;

    std::vector<uint32_t> pattern(n_u32_mapped);
    for (size_t i = 0; i < n_u32_mapped; i++) {
        pattern[i] = (uint32_t) (i * 2654435761u ^ 0xA5A55A5Au);
    }
    std::vector<uint32_t> readback(n_u32_mapped, 0);

    // 1. mapped VMM buffer -> partial tail evict -> restore -> repeat evict -> restore
    ggml_init_params wparams = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * wctx = ggml_init(wparams);
    ggml_tensor * t = ggml_new_tensor_1d(wctx, GGML_TYPE_I32, (int64_t) n_u32_mapped);

    fn_set_mode(1);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);
    fn_set_mode(0);
    if (!buf) {
        fprintf(stderr, "FAIL: VMM mapped alloc failed\n");
        ggml_free(wctx);
        return false;
    }

    ggml_backend_tensor_set(t, pattern.data(), 0, n_bytes_mapped);

    size_t free_before = 0, total = 0;
    ggml_backend_dev_memory(dev, &free_before, &total);

    size_t evicted = fn_evict(buf, chunk_64m);
    if (evicted < chunk_64m || fn_evicted(buf) != evicted) {
        fprintf(stderr, "FAIL: expected >=64 MiB evicted, got %zu\n", evicted);
        return false;
    }

    size_t free_after = 0;
    ggml_backend_dev_memory(dev, &free_after, &total);
    if (free_after <= free_before) {
        fprintf(stderr, "FAIL: free VRAM did not increase after evict (before=%zu after=%zu)\n", free_before, free_after);
        return false;
    }

    if (!fn_restore(buf) || fn_evicted(buf) != 0) {
        fprintf(stderr, "FAIL: VMM restore failed\n");
        return false;
    }

    ggml_backend_tensor_get(t, readback.data(), 0, n_bytes_mapped);
    if (std::memcmp(pattern.data(), readback.data(), n_bytes_mapped) != 0) {
        fprintf(stderr, "FAIL: data mismatch after first VMM evict/restore\n");
        return false;
    }

    // repeat eviction (warm shadow)
    evicted = fn_evict(buf, chunk_64m);
    if (evicted < chunk_64m || !fn_restore(buf)) {
        fprintf(stderr, "FAIL: repeat VMM evict/restore failed\n");
        return false;
    }
    std::fill(readback.begin(), readback.end(), 0);
    ggml_backend_tensor_get(t, readback.data(), 0, n_bytes_mapped);
    if (std::memcmp(pattern.data(), readback.data(), n_bytes_mapped) != 0) {
        fprintf(stderr, "FAIL: data mismatch after repeat VMM evict/restore\n");
        return false;
    }

    // 1b. warm shadow coherence: write via every write path while all-mapped, re-evict, restore, verify
    {
        std::vector<uint32_t> expected = pattern;
        const size_t tail_off = chunk_64m + 1024;
        const size_t span_off = chunk_64m - 512;

        // clear -> re-evict -> restore -> verify all 0x11
        ggml_backend_buffer_clear(buf, 0x11);
        std::memset(expected.data(), 0x11, n_bytes_mapped);

        // set_tensor (straddling chunk boundary)
        std::vector<uint32_t> patch(512, 0x22334455u);
        ggml_backend_tensor_set(t, patch.data(), span_off, patch.size() * sizeof(uint32_t));
        std::memcpy((uint8_t *) expected.data() + span_off, patch.data(), patch.size() * sizeof(uint32_t));

        // memset_tensor (in evicted-shadowed tail)
        ggml_backend_tensor_memset(t, 0x77, tail_off, 4096);
        std::memset((uint8_t *) expected.data() + tail_off, 0x77, 4096);

        // set_tensor_2d
        std::vector<uint32_t> rows_src(4 * 16, 0xCAFEBABEu);
        ggml_backend_tensor_set_2d(t, rows_src.data(), tail_off + 8192, 16 * sizeof(uint32_t), 4, 32 * sizeof(uint32_t), 16 * sizeof(uint32_t));
        for (size_t r = 0; r < 4; r++) {
            std::memcpy((uint8_t *) expected.data() + tail_off + 8192 + r * 32 * sizeof(uint32_t),
                        (const uint8_t *) rows_src.data() + r * 16 * sizeof(uint32_t), 16 * sizeof(uint32_t));
        }

        // set_tensor_n
        std::vector<uint32_t> n_src(64, 0x0F1E2D3Cu);
        ggml_tensor * ts[1] = { t };
        size_t offs[1] = { tail_off + 16384 };
        size_t szs[1] = { n_src.size() * sizeof(uint32_t) };
        size_t doffs[1] = { 0 };
        ggml_backend_tensor_set_n(ts, n_src.data(), offs, szs, doffs, 1);
        std::memcpy((uint8_t *) expected.data() + offs[0], n_src.data(), szs[0]);

        // cpy_tensor from a normal CUDA buffer into the warm-shadowed VMM buffer
        ggml_context * sctx = ggml_init(wparams);
        ggml_tensor * src_t = ggml_new_tensor_1d(sctx, GGML_TYPE_I32, (int64_t) n_u32_mapped);
        ggml_backend_buffer_t sbuf = ggml_backend_alloc_ctx_tensors_from_buft(sctx, buft);
        ggml_backend_tensor_set(src_t, pattern.data(), 0, n_bytes_mapped);
        ggml_backend_tensor_copy(src_t, t);
        expected = pattern;

        if (fn_evict(buf, chunk_64m) < chunk_64m || !fn_restore(buf)) {
            fprintf(stderr, "FAIL: warm-shadow cpy_tensor re-evict/restore failed\n");
            return false;
        }
        std::fill(readback.begin(), readback.end(), 0);
        ggml_backend_tensor_get(t, readback.data(), 0, n_bytes_mapped);
        if (std::memcmp(expected.data(), readback.data(), n_bytes_mapped) != 0) {
            fprintf(stderr, "FAIL: warm-shadow coherence mismatch after cpy_tensor\n");
            return false;
        }
        ggml_backend_buffer_free(sbuf);
        ggml_free(sctx);

        // repeat set/memset/2d/n without cpy_tensor overwrite, re-evict, restore, verify
        ggml_backend_buffer_clear(buf, 0x11);
        std::memset(expected.data(), 0x11, n_bytes_mapped);
        ggml_backend_tensor_set(t, patch.data(), span_off, patch.size() * sizeof(uint32_t));
        std::memcpy((uint8_t *) expected.data() + span_off, patch.data(), patch.size() * sizeof(uint32_t));
        ggml_backend_tensor_memset(t, 0x77, tail_off, 4096);
        std::memset((uint8_t *) expected.data() + tail_off, 0x77, 4096);
        ggml_backend_tensor_set_2d(t, rows_src.data(), tail_off + 8192, 16 * sizeof(uint32_t), 4, 32 * sizeof(uint32_t), 16 * sizeof(uint32_t));
        for (size_t r = 0; r < 4; r++) {
            std::memcpy((uint8_t *) expected.data() + tail_off + 8192 + r * 32 * sizeof(uint32_t),
                        (const uint8_t *) rows_src.data() + r * 16 * sizeof(uint32_t), 16 * sizeof(uint32_t));
        }
        ggml_backend_tensor_set_n(ts, n_src.data(), offs, szs, doffs, 1);
        std::memcpy((uint8_t *) expected.data() + offs[0], n_src.data(), szs[0]);

        if (fn_evict(buf, chunk_64m) < chunk_64m || !fn_restore(buf)) {
            fprintf(stderr, "FAIL: warm-shadow write re-evict/restore failed\n");
            return false;
        }
        std::fill(readback.begin(), readback.end(), 0);
        ggml_backend_tensor_get(t, readback.data(), 0, n_bytes_mapped);
        if (std::memcmp(expected.data(), readback.data(), n_bytes_mapped) != 0) {
            fprintf(stderr, "FAIL: warm-shadow coherence mismatch after writes\n");
            return false;
        }
    }

    // 1c. partially evicted (head mapped, tail unmapped) boundary-spanning read/write/memset/2D/copy
    {
        std::vector<uint32_t> expected = pattern;
        ggml_backend_tensor_set(t, pattern.data(), 0, n_bytes_mapped);
        if (fn_evict(buf, chunk_64m) < chunk_64m) {
            fprintf(stderr, "FAIL: partial evict for 1c failed\n");
            return false;
        }

        const size_t span_off = chunk_64m - 1024;
        std::vector<uint32_t> span_patch(512, 0x13579BDFu); // 2048 bytes straddling 64 MiB
        ggml_backend_tensor_set(t, span_patch.data(), span_off, span_patch.size() * sizeof(uint32_t));
        std::memcpy((uint8_t *) expected.data() + span_off, span_patch.data(), span_patch.size() * sizeof(uint32_t));

        ggml_backend_tensor_memset(t, 0x5A, span_off + 2048, 4096);
        std::memset((uint8_t *) expected.data() + span_off + 2048, 0x5A, 4096);

        std::vector<uint32_t> span_read(2048, 0);
        ggml_backend_tensor_get(t, span_read.data(), span_off, span_read.size() * sizeof(uint32_t));
        if (std::memcmp((const uint8_t *) expected.data() + span_off, span_read.data(), span_read.size() * sizeof(uint32_t)) != 0) {
            fprintf(stderr, "FAIL: partial-evict boundary read/write/memset mismatch\n");
            return false;
        }

        std::vector<uint32_t> r2d(2 * 512, 0x2468ACE0u);
        ggml_backend_tensor_set_2d(t, r2d.data(), span_off, 512 * sizeof(uint32_t), 2, 1024 * sizeof(uint32_t), 512 * sizeof(uint32_t));
        std::vector<uint32_t> r2d_back(2 * 512, 0);
        ggml_backend_tensor_get_2d(t, r2d_back.data(), span_off, 512 * sizeof(uint32_t), 2, 1024 * sizeof(uint32_t), 512 * sizeof(uint32_t));
        if (std::memcmp(r2d.data(), r2d_back.data(), r2d.size() * sizeof(uint32_t)) != 0) {
            fprintf(stderr, "FAIL: partial-evict 2D read/write mismatch\n");
            return false;
        }
        for (size_t r = 0; r < 2; r++) {
            std::memcpy((uint8_t *) expected.data() + span_off + r * 1024 * sizeof(uint32_t),
                        (const uint8_t *) r2d.data() + r * 512 * sizeof(uint32_t), 512 * sizeof(uint32_t));
        }

        if (!fn_restore(buf)) {
            fprintf(stderr, "FAIL: partial-evict restore failed\n");
            return false;
        }
        std::fill(readback.begin(), readback.end(), 0);
        ggml_backend_tensor_get(t, readback.data(), 0, n_bytes_mapped);
        if (std::memcmp(expected.data(), readback.data(), n_bytes_mapped) != 0) {
            fprintf(stderr, "FAIL: partial-evict restore readback mismatch\n");
            return false;
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(wctx);

    // 2. host-staged VMM buffer straddling a 64 MiB chunk boundary + quantized padded tensor
    const size_t n_bytes_staged = 96ull * 1024 * 1024;
    const size_t n_u32_staged = n_bytes_staged / sizeof(uint32_t);
    wctx = ggml_init(wparams);
    t = ggml_new_tensor_1d(wctx, GGML_TYPE_I32, (int64_t) n_u32_staged);
    ggml_tensor * tq = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, 32, 4); // ne0=32 is not a multiple of MATRIX_ROW_PADDING

    fn_set_mode(2);
    buf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);
    fn_set_mode(0);
    if (!buf) {
        fprintf(stderr, "FAIL: VMM host-staged alloc failed\n");
        ggml_free(wctx);
        return false;
    }

    if (fn_evicted(buf) < n_bytes_staged) {
        fprintf(stderr, "FAIL: host-staged buffer should start fully evicted\n");
        return false;
    }

    const size_t q_bytes = ggml_nbytes(tq);
    std::vector<uint8_t> q_pat(q_bytes, 0x3C);
    std::vector<uint8_t> q_back(q_bytes, 0);
    ggml_backend_tensor_set(t, pattern.data(), 0, n_bytes_staged);
    ggml_backend_tensor_set(tq, q_pat.data(), 0, q_bytes);

    readback.assign(n_u32_staged, 0);
    ggml_backend_tensor_get(t, readback.data(), 0, n_bytes_staged);
    ggml_backend_tensor_get(tq, q_back.data(), 0, q_bytes);
    if (std::memcmp(pattern.data(), readback.data(), n_bytes_staged) != 0 ||
            std::memcmp(q_pat.data(), q_back.data(), q_bytes) != 0) {
        fprintf(stderr, "FAIL: host-staged readback mismatch while unmapped\n");
        return false;
    }

    if (!fn_restore(buf) || fn_evicted(buf) != 0) {
        fprintf(stderr, "FAIL: host-staged restore failed\n");
        return false;
    }
    std::fill(readback.begin(), readback.end(), 0);
    std::fill(q_back.begin(), q_back.end(), 0);
    ggml_backend_tensor_get(t, readback.data(), 0, n_bytes_staged);
    ggml_backend_tensor_get(tq, q_back.data(), 0, q_bytes);
    if (std::memcmp(pattern.data(), readback.data(), n_bytes_staged) != 0 ||
            std::memcmp(q_pat.data(), q_back.data(), q_bytes) != 0) {
        fprintf(stderr, "FAIL: host-staged readback mismatch after restore\n");
        return false;
    }

    if (fn_evict(buf, SIZE_MAX) < n_bytes_staged || fn_evicted(buf) < n_bytes_staged) {
        fprintf(stderr, "FAIL: host-staged full evict failed\n");
        return false;
    }

    ggml_backend_buffer_free(buf);
    ggml_free(wctx);

    // 3. active ggml_backend_cuda_pool_release test: run graph -> release pool -> re-run graph
    if (fn_pool_rel) {
        ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
        if (gpu) {
            const size_t n_elem = 4096;
            ggml_context * pctx = ggml_init(wparams);
            ggml_tensor * a = ggml_new_tensor_1d(pctx, GGML_TYPE_F32, (int64_t) n_elem);
            ggml_tensor * b = ggml_new_tensor_1d(pctx, GGML_TYPE_F32, (int64_t) n_elem);
            ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors_from_buft(pctx, buft);
            std::vector<float> va(n_elem, 2.0f), vb(n_elem, 5.0f), vo(n_elem, 0.0f);
            ggml_backend_tensor_set(a, va.data(), 0, n_elem * sizeof(float));
            ggml_backend_tensor_set(b, vb.data(), 0, n_elem * sizeof(float));

            ggml_gallocr_t pgalloc = ggml_gallocr_new(buft);
            for (int iter = 0; iter < 2; iter++) {
                ggml_init_params gparams = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
                ggml_context * gctx = ggml_init(gparams);
                ggml_tensor * out = nullptr;
                ggml_cgraph * gf = build_test_graph(gctx, a, b, &out);
                if (!ggml_gallocr_reserve(pgalloc, gf) || !ggml_gallocr_alloc_graph(pgalloc, gf) ||
                        ggml_backend_graph_compute(gpu, gf) != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "FAIL: pool_release compute failed on iter %d\n", iter);
                    return false;
                }
                ggml_backend_synchronize(gpu);
                ggml_backend_tensor_get(out, vo.data(), 0, n_elem * sizeof(float));
                if (std::fabs(vo[0] - 7.0f) > 1e-5f) {
                    fprintf(stderr, "FAIL: pool_release output mismatch on iter %d\n", iter);
                    return false;
                }
                ggml_free(gctx);
                if (iter == 0) {
                    fn_pool_rel(gpu);
                }
            }
            ggml_gallocr_free(pgalloc);
            ggml_backend_buffer_free(pbuf);
            ggml_free(pctx);
            ggml_backend_free(gpu);
        }
    }

    return true;
}

int main() {
    ggml_backend_load_all();

    if (!test_gallocr_release_standalone()) {
        return 1;
    }
    printf("PASS: test_gallocr_release_standalone\n");

    if (!test_sched_release_shared()) {
        return 1;
    }
    printf("PASS: test_sched_release_shared\n");

    if (!test_cuda_vmm_swap()) {
        return 1;
    }
    printf("PASS: test_cuda_vmm_swap\n");

    return 0;
}
