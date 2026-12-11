// Distance fields on the GPU, written directly in CUDA (cpp/src/field_cuda.cu).
// Same output as pr::distance_field and pipe_routing.gpu.distance_fields, for several goals at once.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "pipe_routing/router.hpp"

namespace pr::cuda {

enum class FieldMethod {
    Wavefront,  // every cell relaxed each pass: O(cells x longest distance) work, no atomics
    Bfs,        // level-synchronous frontier BFS with atomicCAS: O(cells) work, one launch per level
};

struct FieldStats {
    int steps = 0;           // wavefront passes (counted in batches of 16) or BFS launches (levels + 1)
    double compute_ms = 0;   // GPU timeline from the first to the last kernel (CUDA events), with the grid
                             // already on the device; includes the small per-check / per-level host syncs
    double total_ms = 0;     // wall time including allocation and host <-> device copies
};

bool available();            // a CUDA device is present
std::string device_name();

// blocked: one byte per cell, non-zero = blocked. goals: flat cell indices. out: goals.size() * cells floats.
FieldStats distance_fields(Dims dims, const uint8_t* blocked, const std::vector<int>& goals, FieldMethod method,
                           float* out);

}  // namespace pr::cuda
