#include "common-context.cuh"

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op);

// Returns whether the Fast Walsh-Hadamard transform could be used.
bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst);

// Threads per block for one-block-per-transform FWHT at width n.
// For decode/verify sizes (<= 64 transforms), use min(n/2, 1024) threads (bit-identical butterfly).
// GGML_CUDA_FWHT_NT overrides the wide value (256 disables it).
static inline int ggml_cuda_fwht_block_threads(const int n, const int64_t n_transforms) {
    static const int wide_override = getenv("GGML_CUDA_FWHT_NT") ? atoi(getenv("GGML_CUDA_FWHT_NT")) : 0;
    if (n_transforms > 64 || n < 512) {
        return 256;
    }
    const int nt = wide_override > 0 ? wide_override : (n/2 < 1024 ? n/2 : 1024);
    return (nt == 512 || nt == 1024) && nt <= n ? nt : 256;
}
