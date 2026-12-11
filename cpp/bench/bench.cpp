// Scaling benchmark: a fab-like box scene at increasing resolution.
// Usage: bench [max_scale]   (scale 1 = 60 x 40 x 10 cells; scale s multiplies every axis by s)
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "pipe_routing/router.hpp"

using namespace pr;

struct Box {
    int x, y, z, w, d, h;
};

int main(int argc, char** argv) {
    const int max_scale = argc > 1 ? std::atoi(argv[1]) : 4;
    std::printf("%5s %16s %10s %12s %10s %10s %14s\n", "scale", "grid", "cells", "A* states", "solve s",
                "iters", "states/s");
    for (int s = 1; s <= max_scale; ++s) {
        Dims d{60 * s, 40 * s, 10 * s};
        std::vector<uint8_t> obs(d.cells(), 0), ko(d.cells(), 0);
        auto fill = [&](Box b) {
            for (int x = b.x * s; x < (b.x + b.w) * s; ++x)
                for (int y = b.y * s; y < (b.y + b.d) * s; ++y)
                    for (int z = b.z * s; z < (b.z + b.h) * s; ++z)
                        if (d.inside({x, y, z})) obs[d.index({x, y, z})] = 1;
        };
        for (int x = 5; x < 60; x += 10)
            for (int y = 5; y < 40; y += 10) fill({x, y, 0, 1, 1, 10});
        for (Box t : {Box{10, 12, 0, 6, 6, 4}, {24, 12, 0, 6, 6, 4}, {38, 12, 0, 6, 6, 4}, {10, 26, 0, 6, 6, 4},
                      {24, 26, 0, 6, 6, 4}, {38, 26, 0, 6, 6, 4}})
            fill(t);
        fill({0, 20, 6, 60, 2, 2});
        for (Box t : {Box{14, 6, 8, 2, 12, 1}, {30, 4, 7, 2, 14, 1}, {18, 24, 8, 14, 2, 1}, {44, 26, 8, 2, 12, 1}})
            fill(t);
        const int tops[6][2] = {{12, 14}, {26, 14}, {40, 14}, {12, 28}, {26, 28}, {40, 28}};
        // ceiling zone rule: pipes stay at z >= 7 (scaled) except vertical drops above outlets
        for (int x = 0; x < d.nx; ++x)
            for (int y = 0; y < d.ny; ++y)
                for (int z = 4 * s; z < 7 * s; ++z) ko[d.index({x, y, z})] = 1;
        std::vector<NetSpec> nets = {{"PCW", {0, 2 * s, 8 * s}, {}, 0}, {"UPW", {0, 37 * s, 8 * s}, {}, 0}};
        for (auto& t : tops) {
            for (int k = 0; k < 2; ++k) {
                const int x = (t[0] + 2 * k) * s, y = (t[1] + 2 * k) * s;
                nets[k].outlets.push_back({x, y, 4 * s});
                for (int z = 4 * s; z < 7 * s; ++z) ko[d.index({x, y, z})] = 0;
            }
        }
        SolveParams p;
        p.costs.bend = 6.0f * s;  // keep the elbow penalty worth the same distance in metres
        p.costs.step = 1.0f;
        const auto t0 = std::chrono::steady_clock::now();
        auto r = solve(d, obs, ko, nets, p);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const auto v = check(d, obs, ko, nets, r);
        char grid[32];
        std::snprintf(grid, sizeof grid, "%dx%dx%d", d.nx, d.ny, d.nz);
        std::printf("%5d %16s %10lld %12lld %10.3f %10zu %14.3g%s\n", s, grid, (long long)d.cells(),
                    (long long)r.expanded, sec, r.log.size(), r.expanded / sec,
                    r.feasible && v.total() == 0 ? "" : "  (INFEASIBLE)");
    }
}
