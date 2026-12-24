#pragma once

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)

#include "common-context.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

struct ggml_cuda_vmm_buffer {
    static constexpr size_t CHUNK_SIZE_TARGET = 64ull * 1024 * 1024;

    struct chunk {
        size_t offset    = 0;
        size_t size      = 0;
        void * host_ptr  = nullptr;
        bool   owns_host = false;
        bool   mapped    = false;
    };

    int          device          = -1;
    int          physical_device = -1;
    CUdeviceptr  va_base         = 0;
    size_t       va_size         = 0;
    size_t       granularity     = 0;
    size_t       mapped_count    = 0;
    size_t       shadow_count    = 0;
    void *       shadow_slab     = nullptr;
    cudaStream_t copy_stream     = nullptr;

    std::vector<chunk> chunks;

    ggml_cuda_vmm_buffer() = default;

    ggml_cuda_vmm_buffer(const ggml_cuda_vmm_buffer &) = delete;
    ggml_cuda_vmm_buffer & operator=(const ggml_cuda_vmm_buffer &) = delete;

    ~ggml_cuda_vmm_buffer() {
        release();
    }

    void release() {
        if (device >= 0) {
            ggml_cuda_set_device(device);
        }
        if (va_base != 0) {
            for (auto & c : chunks) {
                if (c.mapped) {
                    CUresult err = cuMemUnmap(va_base + c.offset, c.size);
                    if (err != CUDA_SUCCESS) {
                        GGML_LOG_ERROR("%s: cuMemUnmap failed: %s\n", __func__, cu_get_error_str(err));
                    }
                    c.mapped = false;
                }
            }
            CUresult err = cuMemAddressFree(va_base, va_size);
            if (err != CUDA_SUCCESS) {
                GGML_LOG_ERROR("%s: cuMemAddressFree failed: %s\n", __func__, cu_get_error_str(err));
            }
            va_base = 0;
        }
        for (auto & c : chunks) {
            if (c.owns_host && c.host_ptr != nullptr) {
                (void) cudaFreeHost(c.host_ptr);
                c.host_ptr = nullptr;
                c.owns_host = false;
            }
        }
        chunks.clear();
        if (shadow_slab != nullptr) {
            (void) cudaFreeHost(shadow_slab);
            shadow_slab = nullptr;
        }
        if (copy_stream != nullptr) {
            (void) cudaStreamDestroy(copy_stream);
            copy_stream = nullptr;
        }
        va_size = 0;
        mapped_count = 0;
        shadow_count = 0;
    }

    bool all_mapped() const {
        return mapped_count == chunks.size();
    }

    bool has_shadow() const {
        return shadow_slab != nullptr || shadow_count > 0;
    }

    size_t evicted_bytes() const {
        size_t total = 0;
        for (const auto & c : chunks) {
            if (!c.mapped) {
                total += c.size;
            }
        }
        return total;
    }

    bool set_access(CUdeviceptr ptr, size_t size) const {
        bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
        use_peer_access = true;
#endif
        if (use_peer_access) {
            std::vector<CUmemAccessDesc> access_descs;
            bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
            const int device_count = ggml_cuda_info().device_count;
            for (int id = 0; id < device_count; ++id) {
                const int id_physical = ggml_cuda_get_physical_device(id);
                if (id_physical != physical_device) {
                    int can_access_peer = 0;
                    if (cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device) != cudaSuccess || !can_access_peer) {
                        (void) cudaGetLastError();
                        continue;
                    }
                }
                if (physical_seen[id_physical]) {
                    continue;
                }
                physical_seen[id_physical] = true;
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = id_physical;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                access_descs.push_back(access);
            }
            CUresult err = cuMemSetAccess(ptr, size, access_descs.data(), access_descs.size());
            if (err != CUDA_SUCCESS) {
                GGML_LOG_ERROR("%s: cuMemSetAccess failed: %s\n", __func__, cu_get_error_str(err));
                return false;
            }
            return true;
        }

        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = physical_device;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CUresult err = cuMemSetAccess(ptr, size, &access, 1);
        if (err != CUDA_SUCCESS) {
            GGML_LOG_ERROR("%s: cuMemSetAccess failed: %s\n", __func__, cu_get_error_str(err));
            return false;
        }
        return true;
    }

    bool map_chunk(chunk & c) const {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = physical_device;

        CUmemGenericAllocationHandle handle = 0;
        CUresult err = cuMemCreate(&handle, c.size, &prop, 0);
        if (err != CUDA_SUCCESS) {
            GGML_LOG_ERROR("%s: cuMemCreate failed for %.2f MiB on device %d: %s\n",
                __func__, c.size / (1024.0 * 1024.0), device, cu_get_error_str(err));
            return false;
        }

        const CUdeviceptr ptr = va_base + c.offset;
        err = cuMemMap(ptr, c.size, 0, handle, 0);
        CUresult rel_err = cuMemRelease(handle);
        if (err != CUDA_SUCCESS) {
            GGML_LOG_ERROR("%s: cuMemMap failed for %.2f MiB on device %d: %s\n",
                __func__, c.size / (1024.0 * 1024.0), device, cu_get_error_str(err));
            return false;
        }
        if (rel_err != CUDA_SUCCESS) {
            GGML_LOG_ERROR("%s: cuMemRelease failed on device %d: %s\n",
                __func__, device, cu_get_error_str(rel_err));
            (void) cuMemUnmap(ptr, c.size);
            return false;
        }
        if (!set_access(ptr, c.size)) {
            (void) cuMemUnmap(ptr, c.size);
            return false;
        }
        return true;
    }

    bool init(int dev, size_t size, bool start_evicted) {
        if (size == 0) {
            return false;
        }
        const auto & info = ggml_cuda_info().devices[dev];
        if (!info.vmm || info.vmm_granularity == 0) {
            GGML_LOG_ERROR("%s: device %d does not support CUDA VMM\n", __func__, dev);
            return false;
        }

        device = dev;
        physical_device = ggml_cuda_get_physical_device(dev);
        granularity = info.vmm_granularity;
        ggml_cuda_set_device(device);

        cudaError_t cerr = cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking);
        if (cerr != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed on device %d: %s\n",
                __func__, device, cudaGetErrorString(cerr));
            release();
            return false;
        }

        va_size = granularity * ((size + granularity - 1) / granularity);
        const size_t chunk_size = granularity * ((CHUNK_SIZE_TARGET + granularity - 1) / granularity);

        CUresult err = cuMemAddressReserve(&va_base, va_size, granularity, 0, 0);
        if (err != CUDA_SUCCESS) {
            GGML_LOG_ERROR("%s: cuMemAddressReserve failed for %.2f MiB on device %d: %s\n",
                __func__, va_size / (1024.0 * 1024.0), device, cu_get_error_str(err));
            release();
            return false;
        }

        for (size_t off = 0; off < va_size; off += chunk_size) {
            chunk c;
            c.offset = off;
            c.size = std::min(chunk_size, va_size - off);
            chunks.push_back(c);
        }

        if (start_evicted) {
            cerr = cudaHostAlloc(&shadow_slab, va_size, cudaHostAllocDefault);
            if (cerr != cudaSuccess) {
                (void) cudaGetLastError();
                GGML_LOG_ERROR("%s: cudaHostAlloc failed for %.2f MiB: %s\n",
                    __func__, va_size / (1024.0 * 1024.0), cudaGetErrorString(cerr));
                release();
                return false;
            }
            std::memset(shadow_slab, 0, va_size);
            for (auto & c : chunks) {
                c.host_ptr = (char *) shadow_slab + c.offset;
                c.owns_host = false;
                c.mapped = false;
            }
            mapped_count = 0;
            return true;
        }

        for (auto & c : chunks) {
            if (!map_chunk(c)) {
                release();
                return false;
            }
            c.mapped = true;
            mapped_count++;
        }
        return true;
    }

    size_t evict_bytes(size_t target_bytes) {
        if (target_bytes == 0 || mapped_count == 0 || va_base == 0) {
            return 0;
        }
        ggml_cuda_set_device(device);

        std::vector<size_t> to_evict;
        size_t planned = 0;
        for (size_t i = chunks.size(); i-- > 0; ) {
            if (!chunks[i].mapped) {
                continue;
            }
            to_evict.push_back(i);
            planned += chunks[i].size;
            if (planned >= target_bytes) {
                break;
            }
        }
        if (to_evict.empty()) {
            return 0;
        }

        std::vector<size_t> newly_hosted;
        auto rollback_shadows = [&]() {
            (void) cudaStreamSynchronize(copy_stream);
            (void) cudaGetLastError();
            for (size_t idx : newly_hosted) {
                chunk & c = chunks[idx];
                if (c.owns_host && c.host_ptr != nullptr) {
                    (void) cudaFreeHost(c.host_ptr);
                    c.host_ptr = nullptr;
                    c.owns_host = false;
                    shadow_count--;
                }
            }
        };

        bool need_sync = false;
        for (size_t idx : to_evict) {
            chunk & c = chunks[idx];
            if (c.host_ptr == nullptr) {
                cudaError_t cerr = cudaHostAlloc(&c.host_ptr, c.size, cudaHostAllocDefault);
                if (cerr != cudaSuccess) {
                    (void) cudaGetLastError();
                    GGML_LOG_ERROR("%s: cudaHostAlloc failed for %.2f MiB during eviction: %s\n",
                        __func__, c.size / (1024.0 * 1024.0), cudaGetErrorString(cerr));
                    if (need_sync) {
                        rollback_shadows();
                    }
                    return 0;
                }
                c.owns_host = true;
                shadow_count++;
                newly_hosted.push_back(idx);
                cerr = cudaMemcpyAsync(c.host_ptr, (const void *)(va_base + c.offset), c.size,
                    cudaMemcpyDeviceToHost, copy_stream);
                if (cerr != cudaSuccess) {
                    (void) cudaGetLastError();
                    GGML_LOG_ERROR("%s: D2H copy failed for %.2f MiB during eviction: %s\n",
                        __func__, c.size / (1024.0 * 1024.0), cudaGetErrorString(cerr));
                    rollback_shadows();
                    return 0;
                }
                need_sync = true;
            }
        }

        if (need_sync) {
            cudaError_t cerr = cudaStreamSynchronize(copy_stream);
            if (cerr != cudaSuccess) {
                (void) cudaGetLastError();
                GGML_LOG_ERROR("%s: D2H stream sync failed on device %d: %s\n",
                    __func__, device, cudaGetErrorString(cerr));
                rollback_shadows();
                return 0;
            }
        }

        size_t evicted = 0;
        for (size_t idx : to_evict) {
            chunk & c = chunks[idx];
            CUresult err = cuMemUnmap(va_base + c.offset, c.size);
            if (err != CUDA_SUCCESS) {
                GGML_LOG_ERROR("%s: cuMemUnmap failed for %.2f MiB on device %d: %s\n",
                    __func__, c.size / (1024.0 * 1024.0), device, cu_get_error_str(err));
                continue;
            }
            c.mapped = false;
            mapped_count--;
            evicted += c.size;
        }
        return evicted;
    }

    bool restore_all() {
        if (all_mapped() || va_base == 0) {
            return true;
        }
        ggml_cuda_set_device(device);

        std::vector<size_t> newly_mapped;
        auto rollback = [&]() {
            (void) cudaStreamSynchronize(copy_stream);
            (void) cudaGetLastError();
            for (size_t idx : newly_mapped) {
                chunk & c = chunks[idx];
                (void) cuMemUnmap(va_base + c.offset, c.size);
                c.mapped = false;
                mapped_count--;
            }
        };

        for (size_t i = 0; i < chunks.size(); i++) {
            chunk & c = chunks[i];
            if (c.mapped) {
                continue;
            }
            if (!map_chunk(c)) {
                GGML_LOG_ERROR("%s: restore failed at chunk %zu (%.2f MiB needed) on device %d\n",
                    __func__, i, c.size / (1024.0 * 1024.0), device);
                rollback();
                return false;
            }
            c.mapped = true;
            mapped_count++;
            newly_mapped.push_back(i);

            if (c.host_ptr != nullptr) {
                cudaError_t cerr = cudaMemcpyAsync((void *)(va_base + c.offset), c.host_ptr, c.size,
                    cudaMemcpyHostToDevice, copy_stream);
                if (cerr != cudaSuccess) {
                    (void) cudaGetLastError();
                    GGML_LOG_ERROR("%s: H2D copy failed for chunk %zu (%.2f MiB) on device %d: %s\n",
                        __func__, i, c.size / (1024.0 * 1024.0), device, cudaGetErrorString(cerr));
                    rollback();
                    return false;
                }
            }
        }

        if (!newly_mapped.empty()) {
            cudaError_t cerr = cudaStreamSynchronize(copy_stream);
            if (cerr != cudaSuccess) {
                (void) cudaGetLastError();
                GGML_LOG_ERROR("%s: H2D stream sync failed on device %d: %s\n",
                    __func__, device, cudaGetErrorString(cerr));
                rollback();
                return false;
            }
        }
        return true;
    }

    void write(size_t offset, const void * data, size_t size) {
        if (size == 0) {
            return;
        }
        GGML_ASSERT(offset + size <= va_size);
        const char * src = (const char *) data;
        size_t pos = offset;
        size_t rem = size;
        bool need_sync = false;

        for (const auto & c : chunks) {
            if (pos >= c.offset + c.size) {
                continue;
            }
            const size_t in_chunk = pos - c.offset;
            const size_t n = std::min(rem, c.size - in_chunk);
            if (c.host_ptr != nullptr) {
                std::memcpy((char *) c.host_ptr + in_chunk, src, n);
            }
            if (c.mapped) {
                if (!need_sync) {
                    ggml_cuda_set_device(device);
                }
                CUDA_CHECK(cudaMemcpyAsync((char *)(va_base + c.offset) + in_chunk, src, n,
                    cudaMemcpyHostToDevice, cudaStreamPerThread));
                need_sync = true;
            } else {
                GGML_ASSERT(c.host_ptr != nullptr);
            }
            src += n;
            pos += n;
            rem -= n;
            if (rem == 0) {
                break;
            }
        }
        if (need_sync) {
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }

    void read(size_t offset, void * data, size_t size) const {
        if (size == 0) {
            return;
        }
        GGML_ASSERT(offset + size <= va_size);
        char * dst = (char *) data;
        size_t pos = offset;
        size_t rem = size;
        bool need_sync = false;

        for (const auto & c : chunks) {
            if (pos >= c.offset + c.size) {
                continue;
            }
            const size_t in_chunk = pos - c.offset;
            const size_t n = std::min(rem, c.size - in_chunk);
            if (c.mapped) {
                if (!need_sync) {
                    ggml_cuda_set_device(device);
                }
                CUDA_CHECK(cudaMemcpyAsync(dst, (const char *)(va_base + c.offset) + in_chunk, n,
                    cudaMemcpyDeviceToHost, cudaStreamPerThread));
                need_sync = true;
            } else {
                GGML_ASSERT(c.host_ptr != nullptr);
                std::memcpy(dst, (const char *) c.host_ptr + in_chunk, n);
            }
            dst += n;
            pos += n;
            rem -= n;
            if (rem == 0) {
                break;
            }
        }
        if (need_sync) {
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }

    void memset(size_t offset, uint8_t value, size_t size) {
        if (size == 0) {
            return;
        }
        GGML_ASSERT(offset + size <= va_size);
        size_t pos = offset;
        size_t rem = size;
        bool need_sync = false;

        for (const auto & c : chunks) {
            if (pos >= c.offset + c.size) {
                continue;
            }
            const size_t in_chunk = pos - c.offset;
            const size_t n = std::min(rem, c.size - in_chunk);
            if (c.host_ptr != nullptr) {
                std::memset((char *) c.host_ptr + in_chunk, value, n);
            }
            if (c.mapped) {
                if (!need_sync) {
                    ggml_cuda_set_device(device);
                }
                CUDA_CHECK(cudaMemsetAsync((char *)(va_base + c.offset) + in_chunk, value, n,
                    cudaStreamPerThread));
                need_sync = true;
            } else {
                GGML_ASSERT(c.host_ptr != nullptr);
            }
            pos += n;
            rem -= n;
            if (rem == 0) {
                break;
            }
        }
        if (need_sync) {
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
};

#endif // defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
