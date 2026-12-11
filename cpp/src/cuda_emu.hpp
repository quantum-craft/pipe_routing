// CPU stand-in for the small part of the CUDA runtime that field_cuda.cu uses.
//
// With -DPR_EMULATE, field_cuda.cu compiles as plain C++: "device" memory is host memory, and a kernel launch
// runs every thread of the grid one after another, in a shuffled order. That is one valid schedule of the
// real kernels, so it checks the index arithmetic, bounds, queue handling and the host loop on a machine
// without a GPU (and under the sanitizers). It cannot show data races; the kernels are written so that their
// only shared writes are atomics or benign same-value stores.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__

using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
using cudaEvent_t = int;

inline cudaError_t cudaMalloc(void** p, size_t n) {
    *p = std::malloc(n ? n : 1);
    return *p ? cudaSuccess : 2;
}
inline cudaError_t cudaFree(void* p) {
    std::free(p);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) {
    std::memcpy(d, s, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* d, int v, size_t n) {
    std::memset(d, v, n);
    return cudaSuccess;
}
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t*) { return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, int = 0) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) {
    *ms = 0;
    return cudaSuccess;
}
inline cudaError_t cudaGetDeviceCount(int* n) {
    *n = 1;
    return cudaSuccess;
}
inline const char* cudaGetErrorString(cudaError_t) { return "emulated CUDA error"; }

inline int atomicCAS(int* a, int expected, int desired) {
    const int old = *a;
    if (old == expected) *a = desired;
    return old;
}
inline float __int_as_float(int i) {
    float f;
    std::memcpy(&f, &i, sizeof f);
    return f;
}
inline unsigned long long atomicAdd(unsigned long long* a, unsigned long long v) {
    const unsigned long long old = *a;
    *a += v;
    return old;
}

namespace pr_emu {
inline thread_local long long tid = 0, stride = 1;
inline std::mt19937& rng() {
    static std::mt19937 r(12345);
    return r;
}
}  // namespace pr_emu

#define PR_TID (pr_emu::tid)
#define PR_STRIDE (pr_emu::stride)

// Every thread of the grid, sequentially, in a random order.
#define PR_LAUNCH(blocks, threads, kernel, ...)                                       \
    do {                                                                              \
        const long long n_threads_ = (long long)(blocks) * (threads);                 \
        std::vector<long long> order_(n_threads_);                                    \
        std::iota(order_.begin(), order_.end(), 0LL);                                 \
        std::shuffle(order_.begin(), order_.end(), pr_emu::rng());                    \
        pr_emu::stride = n_threads_;                                                  \
        for (long long t_ : order_) {                                                 \
            pr_emu::tid = t_;                                                         \
            kernel(__VA_ARGS__);                                                      \
        }                                                                             \
    } while (0)
