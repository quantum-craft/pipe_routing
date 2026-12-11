// CUDA kernels for obstacle-aware distance fields (see field_cuda.cu for the host side).
//
// Layout: d[b * N + c], b = goal (batch), c = (x * ny + y) * nz + z, the same as a C-ordered numpy array
// [goals, nx, ny, nz]. Distances are int32 while computing (exact, and atomicCAS works on them);
// kInf marks "not reached yet". Every kernel uses a grid-stride loop, so any launch size covers the grid.
//
// A cell is passable for goal b if it is free or it is goal b itself (a goal may sit in a blocked cell).
#pragma once

#ifndef PR_TID
#define PR_TID ((long long)blockIdx.x * blockDim.x + threadIdx.x)
#define PR_STRIDE ((long long)gridDim.x * blockDim.x)
#endif

namespace pr_kernels {

constexpr int kInf = 0x3fffffff;

struct GridArgs {
    int nx, ny, nz;
    long long n;       // cells per goal
    long long total;   // n * goals
};

__device__ __forceinline__ bool passable(const unsigned char* __restrict__ free_cells,
                                         const int* __restrict__ goals, int b, long long c) {
    return free_cells[c] || c == goals[b];
}

// Calls fn(neighbour cell) for the up to 6 face neighbours of cell c that lie inside the grid.
template <class Fn>
__device__ __forceinline__ void for_neighbours(const GridArgs& g, long long c, Fn fn) {
    const long long plane = (long long)g.ny * g.nz;
    const int x = (int)(c / plane);
    const int y = (int)((c / g.nz) % g.ny);
    const int z = (int)(c % g.nz);
    if (x > 0) fn(c - plane);
    if (x < g.nx - 1) fn(c + plane);
    if (y > 0) fn(c - g.nz);
    if (y < g.ny - 1) fn(c + g.nz);
    if (z > 0) fn(c - 1);
    if (z < g.nz - 1) fn(c + 1);
}

__global__ void init_fields(GridArgs g, const int* __restrict__ goals, int* __restrict__ d) {
    for (long long i = PR_TID; i < g.total; i += PR_STRIDE) {
        const int b = (int)(i / g.n);
        d[i] = (i - (long long)b * g.n == goals[b]) ? 0 : kInf;
    }
}

// Wavefront relaxation, d = min(d, min over neighbours of d + 1), on every passable cell.
// In place: a thread may already see a neighbour's value from this same pass, which only makes it converge
// sooner. Each cell has one writer, values only go down and never below the true distance, so the fixed
// point is the exact BFS distance whatever the schedule. Work per pass: every cell, so O(cells x distance).
__global__ void wave_step(GridArgs g, const unsigned char* __restrict__ free_cells, const int* __restrict__ goals,
                          int* d, int* changed) {
    for (long long i = PR_TID; i < g.total; i += PR_STRIDE) {
        const int b = (int)(i / g.n);
        const long long c = i - (long long)b * g.n;
        if (!passable(free_cells, goals, b, c)) continue;
        const long long base = (long long)b * g.n;
        int best = d[i];
        for_neighbours(g, c, [&](long long u) {
            const int v = d[base + u];
            if (v + 1 < best) best = v + 1;  // kInf + 1 never wins
        });
        if (best < d[i]) {
            d[i] = best;
            *changed = 1;  // every writer stores the same value
        }
    }
}

// Level-synchronous BFS: one thread per frontier cell. A neighbour is claimed by the first thread whose
// atomicCAS turns it from kInf into level + 1, and only that thread appends it to the next frontier, so every
// cell is expanded once: O(cells) work in total, one launch per level.
__global__ void bfs_expand(GridArgs g, const unsigned char* __restrict__ free_cells, int* d,
                           const long long* __restrict__ frontier, unsigned long long frontier_size,
                           long long* __restrict__ next, unsigned long long* next_size, int level) {
    for (long long t = PR_TID; t < (long long)frontier_size; t += PR_STRIDE) {
        const long long i = frontier[t];
        const int b = (int)(i / g.n);
        const long long c = i - (long long)b * g.n;
        const long long base = (long long)b * g.n;
        for_neighbours(g, c, [&](long long u) {
            if (!free_cells[u]) return;  // the goal is the only blocked cell that is passable, and it is level 0
            if (atomicCAS(&d[base + u], kInf, level + 1) == kInf) {
                const unsigned long long slot = atomicAdd(next_size, 1ULL);
                next[slot] = base + u;
            }
        });
    }
}

// Integer distances to float, +inf where unreached. A blocked cell gets 1 + its best passable neighbour
// (so a search that starts inside one still has a bound); it reads only passable cells, which no thread
// writes here, so there is no ordering issue.
__global__ void finalize(GridArgs g, const unsigned char* __restrict__ free_cells, const int* __restrict__ goals,
                         const int* __restrict__ d, float* __restrict__ out) {
    const float inf = __int_as_float(0x7f800000);
    for (long long i = PR_TID; i < g.total; i += PR_STRIDE) {
        const int b = (int)(i / g.n);
        const long long c = i - (long long)b * g.n;
        const long long base = (long long)b * g.n;
        int v = d[i];
        if (!passable(free_cells, goals, b, c)) {
            int best = kInf;
            for_neighbours(g, c, [&](long long u) {
                if (passable(free_cells, goals, b, u) && d[base + u] < best) best = d[base + u];
            });
            v = best >= kInf ? kInf : best + 1;
        }
        out[i] = v >= kInf ? inf : (float)v;
    }
}

}  // namespace pr_kernels
