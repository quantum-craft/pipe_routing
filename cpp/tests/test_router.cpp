// Plain C++ tests (no framework). Exit code is the number of failures.
#include <algorithm>
#include <cstdio>
#include <random>

#include "pipe_routing/router.hpp"

using namespace pr;

static int failures = 0;
#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                   \
        }                                                                 \
    } while (0)

struct Scene {
    Dims d;
    std::vector<uint8_t> blocked;
    explicit Scene(int nx, int ny, int nz) : d{nx, ny, nz}, blocked(d.cells(), 0) {}
    void set(int x, int y, int z, uint8_t v = 1) { blocked[d.index({x, y, z})] = v; }
    int at(int x, int y, int z) const { return d.index({x, y, z}); }
};

static std::optional<Route> one(Scene& s, Vec3 a, Vec3 b, Costs c = {}) {
    AStar astar(s.d, std::max(0, c.max_bends));
    return astar.search(s.blocked.data(), nullptr, {s.d.index(a)}, s.d.index(b), c);
}

static void test_single_connections() {
    std::puts("single connections");
    Scene s(10, 10, 10);
    auto r = one(s, {0, 0, 0}, {5, 0, 0});
    CHECK(r && r->length == 5 && r->bends == 0);
    r = one(s, {0, 0, 0}, {4, 3, 0});
    CHECK(r && r->length == 7 && r->bends == 1);
    r = one(s, {0, 0, 0}, {3, 3, 3});
    CHECK(r && r->length == 9 && r->bends == 2);
    for (int y = 0; y < 10; ++y)
        for (int z = 0; z < 5; ++z) s.set(3, y, z);
    r = one(s, {0, 0, 0}, {6, 0, 0});
    CHECK(r && r->length > 6);
    for (int c : r->cells) CHECK(!s.blocked[c]);
}

static void test_bend_penalty_and_limit() {
    std::puts("bend penalty and hard limit");
    Scene s(12, 12, 1);
    for (int x = 2; x < 10; ++x)
        for (int y = 2; y < 10; ++y) s.set(x, y, 0, (x == 5 || y == 5) ? 0 : 1);
    auto loose = one(s, {0, 0, 0}, {11, 11, 0}, {1, 0, -1});
    auto strict = one(s, {0, 0, 0}, {11, 11, 0}, {1, 100, -1});
    CHECK(loose && strict && loose->length == 22 && strict->length == 22 && strict->bends == 1);

    Scene w(7, 7, 1);
    for (int x = 0; x < 6; ++x) w.set(x, 3, 0);
    CHECK(!one(w, {0, 0, 0}, {0, 6, 0}, {1, 4, 1}));
    auto r = one(w, {0, 0, 0}, {0, 6, 0}, {1, 4, 2});
    CHECK(r && r->bends == 2);
}

static void test_tree_and_improvement() {
    std::puts("steiner tree: complete, cheaper than separate runs, improve never worse");
    Scene s(10, 10, 1);
    AStar astar(s.d);
    SteinerTree t(s.d, s.at(0, 0, 0), {s.at(8, 0, 0), s.at(8, 8, 0), s.at(0, 8, 0)});
    CHECK(t.build(astar, s.blocked.data(), nullptr, {}));
    CHECK(t.complete());
    CHECK(t.length() < 8 + 16 + 8);

    // random scenes: improvement keeps the tree complete and never makes it more expensive
    std::mt19937 rng(7);
    int strictly_better = 0;
    for (int trial = 0; trial < 60; ++trial) {
        Scene g(24, 24, 4);
        std::bernoulli_distribution wall(0.18);
        for (auto& b : g.blocked) b = wall(rng);
        std::uniform_int_distribution<int> X(0, 23), Z(0, 3);
        const int src = g.at(X(rng), X(rng), Z(rng));
        std::vector<int> outs;
        while (outs.size() < 6) {
            const int o = g.at(X(rng), X(rng), Z(rng));
            if (o != src && std::find(outs.begin(), outs.end(), o) == outs.end()) outs.push_back(o);
        }
        g.blocked[src] = 0;
        for (int o : outs) g.blocked[o] = 0;
        AStar a(g.d);
        SteinerTree tree(g.d, src, outs);
        if (!tree.build(a, g.blocked.data(), nullptr, {})) continue;
        const float before = tree.cost(nullptr, {});
        tree.improve(a, g.blocked.data(), nullptr, {});
        const float after = tree.cost(nullptr, {});
        CHECK(tree.complete());
        CHECK(after <= before + 1e-4f);
        CHECK(after == tree.length() * 1.0f + (tree.elbows() + tree.tees()) * 4.0f);
        for (int c : tree.cells()) CHECK(!g.blocked[c] || c == src || std::find(outs.begin(), outs.end(), c) != outs.end());
        strictly_better += after < before - 1e-4f;
    }
    std::printf("  improvement helped in %d of 60 random scenes\n", strictly_better);
    CHECK(strictly_better > 0);
}

// Two networks compete for one gap. A has a cheap detour, B does not.
// Sequential with A first walls B off; negotiation moves A, whatever the order.
static void test_negotiation_beats_bad_order() {
    std::puts("negotiated congestion vs routing order");
    Dims d{15, 9, 1};
    std::vector<uint8_t> obs(d.cells(), 0), ko(d.cells(), 0);
    for (int y = 0; y < 9; ++y)
        if (y != 4 && y != 8) obs[d.index({7, y, 0})] = 1;
    NetSpec a{"A", {0, 5, 0}, {{14, 5, 0}}, 0};
    NetSpec b{"B", {0, 3, 0}, {{14, 3, 0}}, 0};

    SolveParams seq;
    seq.negotiated = false;
    auto r1 = solve(d, obs, ko, {a, b}, seq);
    CHECK(!r1.feasible);
    CHECK(!r1.nets[1].routed);
    auto r2 = solve(d, obs, ko, {b, a}, seq);
    CHECK(r2.feasible);

    SolveParams neg;
    for (auto order : {std::vector<NetSpec>{a, b}, std::vector<NetSpec>{b, a}}) {
        auto r = solve(d, obs, ko, order, neg);
        CHECK(r.feasible);
        CHECK(check(d, obs, ko, order, r).total() == 0);
        CHECK(r.log.back().total_cost == 52.0f);  // same as the good sequential order (A over the top)
        std::printf("  negotiated (%s first): %zu iterations, total cost %.0f\n", order[0].name.c_str(), r.log.size(),
                    r.log.back().total_cost);
    }
}

static void test_clearance() {
    std::puts("clearance: grown obstacles, connection zone, footprint separation");
    Dims d{20, 12, 6};
    std::vector<uint8_t> obs(d.cells(), 0), ko(d.cells(), 0);
    for (int y = 0; y < 12; ++y)  // a low wall to hop over
        for (int z = 0; z < 3; ++z) obs[d.index({10, y, z})] = 1;
    std::vector<NetSpec> nets = {{"A", {0, 3, 0}, {{19, 3, 0}}, 1}, {"B", {0, 8, 0}, {{19, 8, 0}}, 1}};
    auto r = solve(d, obs, ko, nets, SolveParams{});
    CHECK(r.feasible);
    auto v = check(d, obs, ko, nets, r);
    CHECK(v.total() == 0);
    // over the wall with clearance 1 the pipe must climb to z >= 4
    int top = 0;
    for (int c : r.nets[0].cells) top = std::max(top, d.coord(c).z);
    CHECK(top >= 4);

    // dilate is a box
    std::vector<uint8_t> one(d.cells(), 0);
    one[d.index({5, 5, 3})] = 1;
    auto g = dilate(d, one, 1);
    int count = 0;
    for (auto x : g) count += x;
    CHECK(count == 27);
}

int main() {
    test_single_connections();
    test_bend_penalty_and_limit();
    test_tree_and_improvement();
    test_negotiation_beats_bad_order();
    test_clearance();
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures;
}
