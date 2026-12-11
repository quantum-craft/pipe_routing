// The CUDA distance-field code compiled for the CPU (-DPR_EMULATE, see cpp/src/cuda_emu.hpp) and checked
// against the C++ BFS. Exit code is the number of failures.
#include <cmath>
#include <cstdio>
#include <random>

#include "pipe_routing/field_cuda.hpp"
#include "pipe_routing/router.hpp"

using namespace pr;

static int failures = 0;

static bool same(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!(a[i] == b[i] || (std::isinf(a[i]) && std::isinf(b[i])))) return false;
    return true;
}

static void compare(const char* name, Dims d, const std::vector<uint8_t>& blocked, const std::vector<int>& goals) {
    const size_t N = size_t(d.cells());
    std::vector<float> ref(N * goals.size());
    for (size_t i = 0; i < goals.size(); ++i) distance_field(d, blocked.data(), goals[i], ref.data() + i * N);
    for (auto m : {cuda::FieldMethod::Wavefront, cuda::FieldMethod::Bfs}) {
        std::vector<float> got(ref.size(), -1.0f);
        const auto st = cuda::distance_fields(d, blocked.data(), goals, m, got.data());
        const bool ok = same(ref, got);
        std::printf("  %-28s %-9s steps %4d  %s\n", name, m == cuda::FieldMethod::Bfs ? "bfs" : "wavefront",
                    st.steps, ok ? "ok" : "FAIL");
        failures += !ok;
    }
}

int main() {
    std::mt19937 rng(7);
    // random clutter, several goals at once, one of them inside a blocked cell
    for (int trial = 0; trial < 6; ++trial) {
        Dims d{7 + trial * 3, 5 + trial * 2, 3 + trial};
        std::vector<uint8_t> b(size_t(d.cells()));
        std::bernoulli_distribution p(0.15 + 0.05 * trial);
        for (auto& v : b) v = p(rng);
        std::uniform_int_distribution<int> cell(0, int(d.cells()) - 1);
        std::vector<int> goals{cell(rng), cell(rng), cell(rng)};
        b[goals[0]] = 1;
        compare("random clutter", d, b, goals);
    }
    // serpentine bays: walls with one opening each, alternating sides (long detours)
    {
        Dims d{36, 12, 4};
        std::vector<uint8_t> b(size_t(d.cells()), 0);
        int k = 0;
        for (int x = 6; x < d.nx; x += 6, ++k)
            for (int y = 0; y < d.ny; ++y)
                for (int z = 0; z < d.nz; ++z) {
                    const bool open = (k % 2 == 0 ? y < 2 : y >= d.ny - 2) && z < d.nz / 2;
                    b[d.index({x, y, z})] = open ? 0 : 1;
                }
        compare("serpentine bays", d, b, {d.index({d.nx - 1, d.ny / 2, 1}), d.index({0, 0, 0})});
    }
    // a sealed pocket: cells that cannot reach the goal must come out +inf
    {
        Dims d{9, 9, 3};
        std::vector<uint8_t> b(size_t(d.cells()), 0);
        for (int x = 2; x <= 6; ++x)
            for (int y = 2; y <= 6; ++y)
                for (int z = 0; z < 3; ++z)
                    if (x == 2 || x == 6 || y == 2 || y == 6) b[d.index({x, y, z})] = 1;
        compare("sealed pocket", d, b, {d.index({0, 0, 0})});
    }
    // 1-cell-thin grids (neighbour bounds on every axis)
    compare("line 17x1x1", {17, 1, 1}, std::vector<uint8_t>(17, 0), {5});
    compare("plane 1x6x5", {1, 6, 5}, std::vector<uint8_t>(30, 0), {29, 0});
    std::printf("%d failure(s)\n", failures);
    return failures;
}
