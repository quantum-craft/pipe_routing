// Host side of the CUDA distance fields. Also compiles as plain C++ with -DPR_EMULATE (see cuda_emu.hpp),
// which is how the logic is tested on machines without a GPU.
#include "pipe_routing/field_cuda.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>

#ifdef PR_EMULATE
#include "cuda_emu.hpp"
#else
#include <cuda_runtime.h>
#define PR_LAUNCH(blocks, threads, kernel, ...) kernel<<<(blocks), (threads)>>>(__VA_ARGS__)
#endif

#include "field_kernels.cuh"

namespace pr::cuda {
namespace {

using namespace pr_kernels;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA ") + what + ": " + cudaGetErrorString(e));
}

// Device buffer, freed on scope exit (also when an error throws).
template <class T>
struct DeviceArray {
    T* ptr = nullptr;
    explicit DeviceArray(size_t count) { check(cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)), "malloc"); }
    ~DeviceArray() { cudaFree(ptr); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
};

constexpr int kThreads = 256;
#ifdef PR_EMULATE
constexpr long long kMaxBlocks = 8;  // few emulated threads, so the grid-stride loops are exercised too
#else
constexpr long long kMaxBlocks = 4096;
#endif
constexpr int kCheckEvery = 16;  // wavefront passes between convergence checks (each check syncs the host)

int blocks_for(long long work) { return int(std::clamp((work + kThreads - 1) / kThreads, 1LL, kMaxBlocks)); }

}  // namespace

bool available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

std::string device_name() {
#ifdef PR_EMULATE
    return "CPU emulation";
#else
    cudaDeviceProp p{};
    int dev = 0;
    check(cudaGetDevice(&dev), "get device");
    check(cudaGetDeviceProperties(&p, dev), "device properties");
    return p.name;
#endif
}

FieldStats distance_fields(Dims dims, const uint8_t* blocked, const std::vector<int>& goals, FieldMethod method,
                           float* out) {
    const auto t0 = std::chrono::steady_clock::now();
    FieldStats st;
    const long long n = dims.cells();
    const int B = int(goals.size());
    if (B == 0) return st;
    for (int gi : goals)
        if (gi < 0 || gi >= n) throw std::invalid_argument("goal outside the grid");
    const GridArgs g{dims.nx, dims.ny, dims.nz, n, n * B};

    const size_t cells = static_cast<size_t>(n), all = static_cast<size_t>(g.total);
    std::vector<unsigned char> free_host(cells);
    for (long long c = 0; c < n; ++c) free_host[c] = blocked[c] ? 0 : 1;

    DeviceArray<unsigned char> free_d(cells);
    DeviceArray<int> goals_d(goals.size());
    DeviceArray<int> d(all);
    DeviceArray<float> out_d(all);
    check(cudaMemcpy(free_d.ptr, free_host.data(), cells, cudaMemcpyHostToDevice), "copy grid");
    check(cudaMemcpy(goals_d.ptr, goals.data(), sizeof(int) * goals.size(), cudaMemcpyHostToDevice), "copy goals");

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
    check(cudaEventRecord(start), "event");

    PR_LAUNCH(blocks_for(g.total), kThreads, init_fields, g, goals_d.ptr, d.ptr);
    check(cudaGetLastError(), "init_fields");

    if (method == FieldMethod::Wavefront) {
        DeviceArray<int> changed(1);
        const long long max_steps = n + 1;  // no distance exceeds the number of cells
        while (st.steps < max_steps) {
            check(cudaMemset(changed.ptr, 0, sizeof(int)), "memset");
            for (int k = 0; k < kCheckEvery; ++k)
                PR_LAUNCH(blocks_for(g.total), kThreads, wave_step, g, free_d.ptr, goals_d.ptr, d.ptr, changed.ptr);
            check(cudaGetLastError(), "wave_step");
            st.steps += kCheckEvery;
            int h = 0;
            check(cudaMemcpy(&h, changed.ptr, sizeof(int), cudaMemcpyDeviceToHost), "copy flag");
            if (!h) break;
        }
    } else {
        // the frontier never holds a cell twice, so total cells is a safe capacity for each queue
        DeviceArray<long long> qa(all), qb(all);
        DeviceArray<unsigned long long> next_size(1);
        std::vector<long long> seed(B);
        for (int b = 0; b < B; ++b) seed[b] = (long long)b * n + goals[b];
        check(cudaMemcpy(qa.ptr, seed.data(), sizeof(long long) * B, cudaMemcpyHostToDevice), "copy seeds");
        long long* cur = qa.ptr;
        long long* nxt = qb.ptr;
        unsigned long long size = (unsigned long long)B;
        while (size > 0) {
            check(cudaMemset(next_size.ptr, 0, sizeof(unsigned long long)), "memset");
            PR_LAUNCH(blocks_for((long long)size), kThreads, bfs_expand, g, free_d.ptr, d.ptr, cur, size, nxt,
                      next_size.ptr, st.steps);
            check(cudaGetLastError(), "bfs_expand");
            check(cudaMemcpy(&size, next_size.ptr, sizeof size, cudaMemcpyDeviceToHost), "copy frontier size");
            std::swap(cur, nxt);
            ++st.steps;
        }
    }

    PR_LAUNCH(blocks_for(g.total), kThreads, finalize, g, free_d.ptr, goals_d.ptr, d.ptr, out_d.ptr);
    check(cudaGetLastError(), "finalize");
    check(cudaEventRecord(stop), "event");
    check(cudaEventSynchronize(stop), "event sync");
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    st.compute_ms = ms;

    check(cudaMemcpy(out, out_d.ptr, sizeof(float) * all, cudaMemcpyDeviceToHost), "copy result");
    st.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

}  // namespace pr::cuda
