#include "pipe_routing/router.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>

namespace pr {

namespace {

constexpr int kDX[6] = {1, -1, 0, 0, 0, 0};
constexpr int kDY[6] = {0, 0, 1, -1, 0, 0};
constexpr int kDZ[6] = {0, 0, 0, 0, 1, -1};

struct HeapEntry {
    float f;
    float g;
    int32_t state;
};

// Min-heap on f; on ties prefer the larger g (deeper node), which cuts expansions on open floors.
struct HeapLess {
    bool operator()(const HeapEntry& a, const HeapEntry& b) const {
        if (a.f != b.f) return a.f > b.f;
        return a.g < b.g;
    }
};

int manhattan(Vec3 a, Vec3 b) { return std::abs(a.x - b.x) + std::abs(a.y - b.y) + std::abs(a.z - b.z); }

// Fewest elbows still needed to reach goal from p heading in direction d (admissible).
int bend_lower_bound(Vec3 p, int d, Vec3 goal) {
    const int delta[3] = {goal.x - p.x, goal.y - p.y, goal.z - p.z};
    const int k = (delta[0] != 0) + (delta[1] != 0) + (delta[2] != 0);
    if (k == 0) return 0;
    if (d == kNoDir) return k - 1;
    const int axis = d / 2;
    const bool positive = d % 2 == 0;
    if (delta[axis] != 0 && (delta[axis] > 0) == positive) return k - 1;
    return k;
}

int direction_between(Dims dims, int from, int to) {
    const Vec3 a = dims.coord(from), b = dims.coord(to);
    for (int d = 0; d < 6; ++d)
        if (a.x + kDX[d] == b.x && a.y + kDY[d] == b.y && a.z + kDZ[d] == b.z) return d;
    throw std::logic_error("cells are not neighbours");
}

// In-place separable max filter along one axis with radius r.
template <typename T>
void max_filter_axis(Dims dims, std::vector<T>& a, int axis, int r) {
    const int n[3] = {dims.nx, dims.ny, dims.nz};
    const int64_t stride[3] = {int64_t(dims.ny) * dims.nz, dims.nz, 1};
    const int len = n[axis];
    std::vector<T> line(len), out(len);
    const int o1 = (axis + 1) % 3, o2 = (axis + 2) % 3;
    for (int i = 0; i < n[o1]; ++i) {
        for (int j = 0; j < n[o2]; ++j) {
            const int64_t base = i * stride[o1] + j * stride[o2];
            for (int k = 0; k < len; ++k) line[k] = a[base + k * stride[axis]];
            for (int k = 0; k < len; ++k) {
                T m = line[k];
                const int lo = std::max(0, k - r), hi = std::min(len - 1, k + r);
                for (int q = lo; q <= hi; ++q) m = std::max(m, line[q]);
                out[k] = m;
            }
            for (int k = 0; k < len; ++k) a[base + k * stride[axis]] = out[k];
        }
    }
}

// All cells within Chebyshev distance r of p, clipped to the grid.
template <typename F>
void for_box(Dims dims, Vec3 p, int r, F&& fn) {
    for (int x = std::max(0, p.x - r); x <= std::min(dims.nx - 1, p.x + r); ++x)
        for (int y = std::max(0, p.y - r); y <= std::min(dims.ny - 1, p.y + r); ++y)
            for (int z = std::max(0, p.z - r); z <= std::min(dims.nz - 1, p.z + r); ++z) fn(dims.index({x, y, z}));
}

template <typename T>
T* alloc(int64_t n, bool zeroed) {
    void* p = zeroed ? std::calloc(size_t(n), sizeof(T)) : std::malloc(size_t(n) * sizeof(T));
    if (!p) throw std::bad_alloc();
    return static_cast<T*>(p);
}

}  // namespace

std::vector<uint8_t> dilate(Dims dims, const std::vector<uint8_t>& src, int r) {
    std::vector<uint8_t> a = src;
    if (r > 0)
        for (int axis = 0; axis < 3; ++axis) max_filter_axis(dims, a, axis, r);
    return a;
}

// ---------------------------------------------------------------- Congestion

float Congestion::extra(int cell) const {
    uint8_t p = 0;
    float h = 0;
    if (radius == 0) {
        p = occ[cell];
        if (hist) h = hist[cell];
    } else {
        for_box(dims, dims.coord(cell), radius, [&](int i) {
            p = std::max(p, occ[i]);
            if (hist) h = std::max(h, hist[i]);
        });
    }
    return (step + h) * (1.0f + pres * p) - step;
}

bool Congestion::blocks(int cell) const {
    if (!hard) return false;
    if (radius == 0) return occ[cell] != 0;
    bool any = false;
    for_box(dims, dims.coord(cell), radius, [&](int i) { any = any || occ[i] != 0; });
    return any;
}

// ---------------------------------------------------------------- AStar

AStar::AStar(Dims dims, int max_bends_capacity) : dims_(dims) {
    forbid_stamp_.reset(alloc<uint32_t>(dims.cells(), true));
    ensure_capacity(max_bends_capacity + 1);
}

void AStar::ensure_capacity(int bends_dim) {
    const int64_t states = dims_.cells() * 7 * bends_dim;
    if (states > std::numeric_limits<int32_t>::max()) throw std::length_error("too many states for 32-bit ids");
    if (states > capacity_) {
        g_.reset(alloc<float>(states, false));
        parent_.reset(alloc<int32_t>(states, false));
        stamp_.reset(alloc<uint32_t>(states, true));
        capacity_ = states;
        generation_ = 0;
        std::memset(forbid_stamp_.get(), 0, size_t(dims_.cells()) * sizeof(uint32_t));
    }
    bends_dim_ = bends_dim;
}

std::optional<Route> AStar::search(const uint8_t* blocked, const Congestion* cong, const std::vector<int>& starts,
                                   int goal, const Costs& costs, const std::vector<int>& forbid,
                                   const std::vector<float>& start_costs, const float* dist_to_goal) {
    ensure_capacity(costs.max_bends < 0 ? 1 : costs.max_bends + 1);
    if (++generation_ == 0) {  // wrapped after 2^32 searches: clear once
        std::memset(stamp_.get(), 0, size_t(capacity_) * sizeof(uint32_t));
        std::memset(forbid_stamp_.get(), 0, size_t(dims_.cells()) * sizeof(uint32_t));
        generation_ = 1;
    }
    const uint32_t gen = generation_;
    for (int c : forbid) forbid_stamp_[c] = gen;

    const int B = bends_dim_;
    const bool limited = costs.max_bends >= 0;
    const Vec3 goal_p = dims_.coord(goal);
    const int64_t stride[3] = {int64_t(dims_.ny) * dims_.nz, dims_.nz, 1};
    auto heuristic = [&](Vec3 p, int d, int cell) {
        // length and elbows are bounded separately, so their sum is still a lower bound
        const float len = dist_to_goal ? dist_to_goal[cell] : float(manhattan(p, goal_p));
        return len * costs.step + bend_lower_bound(p, d, goal_p) * costs.bend;
    };

    std::vector<HeapEntry> heap;
    heap.reserve(1 << 12);
    for (size_t i = 0; i < starts.size(); ++i) {
        const int c = starts[i];
        const float g0 = start_costs.empty() ? 0.0f : start_costs[i];
        const int32_t s = (c * 7 + kNoDir) * B;
        if (stamp_[s] == gen && g_[s] <= g0) continue;
        stamp_[s] = gen;
        g_[s] = g0;
        parent_[s] = -1;
        heap.push_back({g0 + heuristic(dims_.coord(c), kNoDir, c), g0, s});
    }
    std::make_heap(heap.begin(), heap.end(), HeapLess{});
    stats_.pushed += int64_t(heap.size());

    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), HeapLess{});
        const HeapEntry e = heap.back();
        heap.pop_back();
        if (e.g > g_[e.state]) continue;  // stale entry (lazy deletion instead of decrease-key)

        const int b = e.state % B;
        const int cd = e.state / B;
        const int d = cd % 7;
        const int c = cd / 7;
        if (c == goal) {
            Route r;
            std::vector<int> dirs;
            for (int32_t s = e.state; s != -1; s = parent_[s]) {
                const int scd = s / B;
                r.cells.push_back(scd / 7);
                dirs.push_back(scd % 7);
            }
            std::reverse(r.cells.begin(), r.cells.end());
            std::reverse(dirs.begin(), dirs.end());
            for (size_t i = 2; i < dirs.size(); ++i) r.bends += dirs[i] != dirs[i - 1];  // first move is free
            r.length = int(r.cells.size()) - 1;
            r.cost = e.g;
            return r;
        }
        ++stats_.expanded;

        const Vec3 p = dims_.coord(c);
        for (int nd = 0; nd < 6; ++nd) {
            if (d != kNoDir && nd == (d ^ 1)) continue;  // no U-turn inside a cell
            const Vec3 q{p.x + kDX[nd], p.y + kDY[nd], p.z + kDZ[nd]};
            if (!dims_.inside(q)) continue;
            const int nc = int(c + (nd & 1 ? -1 : 1) * stride[nd / 2]);
            if (nc != goal && (blocked[nc] || forbid_stamp_[nc] == gen || (cong && cong->blocks(nc)))) continue;
            if (dist_to_goal && std::isinf(dist_to_goal[nc])) continue;  // cannot reach the goal from there
            const bool turn = d != kNoDir && nd != d;
            int nb = b + (turn ? 1 : 0);
            if (limited) {
                if (nb > costs.max_bends) continue;
            } else {
                nb = 0;
            }
            const int32_t ns = (nc * 7 + nd) * B + nb;
            float ng = e.g + costs.step + (turn ? costs.bend : 0.0f);
            if (stamp_[ns] == gen && ng >= g_[ns]) continue;  // cannot improve even before congestion
            if (cong) ng += cong->extra(nc);
            if (stamp_[ns] != gen || ng < g_[ns]) {
                stamp_[ns] = gen;
                g_[ns] = ng;
                parent_[ns] = e.state;
                heap.push_back({ng + heuristic(q, nd, nc), ng, ns});
                std::push_heap(heap.begin(), heap.end(), HeapLess{});
                ++stats_.pushed;
            }
        }
    }
    return std::nullopt;
}

// ---------------------------------------------------------------- SteinerTree

SteinerTree::SteinerTree(Dims dims, int source, std::vector<int> outlets)
    : dims_(dims), source_(source), outlets_(std::move(outlets)) {
    slot_[source_] = 0;
    nodes_.push_back({source_, -1, kNoDir});
}

int SteinerTree::child_count(int cell) const {
    auto it = children_.find(cell);
    return it == children_.end() ? 0 : it->second;
}

void SteinerTree::search_inputs(int goal, const Costs& costs, std::vector<int>& starts,
                                std::vector<float>& start_costs, std::vector<int>& forbid) const {
    std::unordered_map<int, int> only_child_dir;  // for nodes with exactly one child
    for (const auto& n : nodes_)
        if (n.parent >= 0 && child_count(n.parent) == 1) only_child_dir[n.parent] = n.dir;

    starts.clear();
    start_costs.clear();
    forbid.clear();
    for (const auto& n : nodes_) {
        forbid.push_back(n.cell);  // a new branch never runs back through the tree
        if (std::find(outlets_.begin(), outlets_.end(), n.cell) != outlets_.end()) continue;  // pipe ends
        float g0 = costs.bend;  // leaving here adds a branch fitting
        if (n.cell == source_) {
            g0 = 0;  // header
        } else if (child_count(n.cell) == 1 && only_child_dir.at(n.cell) != n.dir) {
            g0 = 0;  // an elbow becomes a tee: still one fitting
        }
        starts.push_back(n.cell);
        start_costs.push_back(g0);
    }
    for (int o : outlets_)
        if (o != goal) forbid.push_back(o);
}

std::optional<Route> SteinerTree::connect(AStar& astar, const uint8_t* blocked, const Congestion* cong,
                                          const Costs& costs, int goal) const {
    std::vector<int> starts, forbid;
    std::vector<float> start_costs;
    search_inputs(goal, costs, starts, start_costs, forbid);
    const float* field = nullptr;
    if (!fields_.empty()) {
        const auto it = std::find(outlets_.begin(), outlets_.end(), goal);
        field = fields_[size_t(it - outlets_.begin())];
    }
    return astar.search(blocked, cong, starts, goal, costs, forbid, start_costs, field);
}

void SteinerTree::add_route(const Route& r) {
    for (size_t i = 1; i < r.cells.size(); ++i) {
        const int cell = r.cells[i], parent = r.cells[i - 1];
        if (in_tree(cell)) throw std::logic_error("route re-enters the tree");
        slot_[cell] = int32_t(nodes_.size());
        nodes_.push_back({cell, parent, direction_between(dims_, parent, cell)});
        ++children_[parent];
    }
}

std::vector<int> SteinerTree::remove_branch(int outlet) {
    std::vector<int> removed;
    int cur = outlet;
    while (true) {
        const int idx = slot_.at(cur);
        const int parent = nodes_[idx].parent;
        const int last = int(nodes_.size()) - 1;
        if (idx != last) {  // swap-remove
            nodes_[idx] = nodes_[last];
            slot_[nodes_[idx].cell] = idx;
        }
        nodes_.pop_back();
        slot_.erase(cur);
        children_.erase(cur);
        removed.push_back(cur);
        if (--children_[parent] == 0) children_.erase(parent);
        const bool is_outlet = std::find(outlets_.begin(), outlets_.end(), parent) != outlets_.end();
        if (parent == source_ || is_outlet || child_count(parent) > 0) break;
        cur = parent;
    }
    return removed;
}

bool SteinerTree::build(AStar& astar, const uint8_t* blocked, const Congestion* cong, const Costs& costs) {
    std::vector<int> remaining;
    for (int o : outlets_)
        if (!in_tree(o)) remaining.push_back(o);
    while (!remaining.empty()) {
        // nearest outlet to the tree by Manhattan distance (stable, like the Python reference)
        std::vector<std::pair<int, int>> keyed;
        for (int o : remaining) {
            const Vec3 op = dims_.coord(o);
            int best = std::numeric_limits<int>::max();
            for (const auto& n : nodes_) best = std::min(best, manhattan(op, dims_.coord(n.cell)));
            keyed.push_back({best, o});
        }
        std::stable_sort(keyed.begin(), keyed.end(), [](auto& a, auto& b) { return a.first < b.first; });
        remaining.clear();
        for (auto& k : keyed) remaining.push_back(k.second);
        const int outlet = remaining.front();
        remaining.erase(remaining.begin());

        auto r = connect(astar, blocked, cong, costs, outlet);
        if (!r) return false;
        const float before = cost(cong, costs);
        add_route(*r);
        // invariant: the search priced exactly what the branch adds to the tree (length, elbows, fittings)
        const float added = cost(cong, costs) - before;
        if (std::abs(added - r->cost) > 1e-3f * (1.0f + r->cost))
            throw std::logic_error("branch cost does not match the tree cost increment");
    }
    return true;
}

int SteinerTree::improve(AStar& astar, const uint8_t* blocked, const Congestion* cong, const Costs& costs,
                         int max_passes) {
    int accepted = 0;
    for (int pass = 0; pass < max_passes; ++pass) {
        bool changed = false;
        for (int o : outlets_) {
            if (!in_tree(o)) continue;
            const float before = cost(cong, costs);
            auto saved_nodes = nodes_;
            auto saved_slot = slot_;
            auto saved_children = children_;
            remove_branch(o);
            auto r = connect(astar, blocked, cong, costs, o);
            if (r) {
                add_route(*r);
                if (cost(cong, costs) < before - 1e-4f) {
                    ++accepted;
                    changed = true;
                    continue;
                }
            }
            nodes_ = std::move(saved_nodes);
            slot_ = std::move(saved_slot);
            children_ = std::move(saved_children);
        }
        if (!changed) break;
    }
    return accepted;
}

int SteinerTree::elbows() const {
    int e = 0;
    for (const auto& n : nodes_) {
        if (n.parent < 0 || n.parent == source_ || child_count(n.parent) != 1) continue;
        e += nodes_[slot_.at(n.parent)].dir != n.dir;
    }
    return e;
}

int SteinerTree::tees() const {
    int t = 0;
    for (const auto& [cell, k] : children_)
        if (cell != source_ && k >= 2) t += k - 1;
    return t;
}

float SteinerTree::cost(const Congestion* cong, const Costs& costs) const {
    float total = 0;
    for (const auto& n : nodes_)
        if (n.parent >= 0) total += costs.step + (cong ? cong->extra(n.cell) : 0.0f);
    return total + float(elbows() + tees()) * costs.bend;
}

int SteinerTree::length() const { return int(nodes_.size()) - 1; }

std::vector<int> SteinerTree::cells() const {
    std::vector<int> c;
    c.reserve(nodes_.size());
    for (const auto& n : nodes_) c.push_back(n.cell);
    return c;
}

std::vector<std::pair<int, int>> SteinerTree::edges() const {
    std::vector<std::pair<int, int>> e;
    for (const auto& n : nodes_)
        if (n.parent >= 0) e.push_back({n.parent, n.cell});
    return e;
}

bool SteinerTree::complete() const {
    for (int o : outlets_)
        if (!in_tree(o)) return false;
    return true;
}

// ---------------------------------------------------------------- solve

namespace {

struct NetData {
    int source;
    std::vector<int> outlets;
    std::vector<int> endpoints;  // source + outlets
    int radius;
    std::vector<uint8_t> blocked;  // hard: grown obstacles (minus connection zone), keep-out, others' endpoints
    std::vector<int> footprint;    // current footprint cells
};

std::vector<int> footprint_of(Dims dims, const std::vector<int>& cells, int r, std::vector<uint32_t>& mark,
                              uint32_t& gen) {
    ++gen;
    std::vector<int> fp;
    for (int c : cells)
        for_box(dims, dims.coord(c), r, [&](int i) {
            if (mark[i] != gen) {
                mark[i] = gen;
                fp.push_back(i);
            }
        });
    return fp;
}

}  // namespace

SolveResult solve(Dims dims, const std::vector<uint8_t>& obstacles, const std::vector<uint8_t>& keep_out,
                  const std::vector<NetSpec>& specs, const SolveParams& params) {
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t N = dims.cells();
    if (int64_t(obstacles.size()) != N || int64_t(keep_out.size()) != N)
        throw std::invalid_argument("grid size mismatch");

    SolveResult result;
    const int n = int(specs.size());
    std::vector<NetData> nets(n);
    for (int k = 0; k < n; ++k) {
        auto& d = nets[k];
        if (!dims.inside(specs[k].source)) throw std::invalid_argument(specs[k].name + ": source outside the grid");
        for (const Vec3& p : specs[k].outlets)
            if (!dims.inside(p)) throw std::invalid_argument(specs[k].name + ": outlet outside the grid");
        d.source = dims.index(specs[k].source);
        for (const Vec3& p : specs[k].outlets) d.outlets.push_back(dims.index(p));
        d.endpoints = d.outlets;
        d.endpoints.insert(d.endpoints.begin(), d.source);
        d.radius = specs[k].radius;
    }

    // hard blocking per network (one pass over the grid per network, once)
    auto blocked_all = hard_blocked(dims, obstacles, keep_out, specs);
    for (int k = 0; k < n; ++k) nets[k].blocked = std::move(blocked_all[k]);

    AStar astar(dims, std::max(0, params.costs.max_bends));
    std::vector<uint32_t> mark(N, 0);
    uint32_t mark_gen = 0;
    std::vector<uint8_t> occ(N, 0);    // how many footprints cover each cell
    std::vector<float> hist(N, 0.0f);  // PathFinder history cost
    std::vector<std::optional<SteinerTree>> trees(n);
    result.nets.resize(n);

    auto route_one = [&](int k, const uint8_t* blocked, const Congestion* cong) -> bool {
        auto& d = nets[k];
        trees[k].emplace(dims, d.source, d.outlets);
        if (size_t(k) < params.fields.size() && !params.fields[k].empty()) trees[k]->set_fields(params.fields[k]);
        if (!trees[k]->build(astar, blocked, cong, params.costs)) return false;
        if (params.improve_trees) trees[k]->improve(astar, blocked, cong, params.costs);
        return true;
    };

    auto record = [&](int k, bool ok) {
        auto& r = result.nets[k];
        r.name = specs[k].name;
        r.routed = ok;
        if (!ok) return;
        r.length = trees[k]->length();
        r.elbows = trees[k]->elbows();
        r.tees = trees[k]->tees();
        r.cost = r.length * params.costs.step + (r.elbows + r.tees) * params.costs.bend;
        r.cells = trees[k]->cells();
        r.edges = trees[k]->edges();
    };

    auto total_cost = [&] {
        float t = 0;
        for (auto& r : result.nets) t += r.cost;
        return t;
    };

    if (!params.negotiated) {
        // sequential: every finished footprint, grown by the next network's radius, becomes a hard obstacle
        bool all = true;
        for (int k = 0; k < n; ++k) {
            Congestion hard{dims, occ.data(), nullptr, nets[k].radius, 0, params.costs.step, true};
            const bool ok = route_one(k, nets[k].blocked.data(), &hard);
            record(k, ok);
            all = all && ok;
            if (ok) {
                nets[k].footprint = footprint_of(dims, trees[k]->cells(), nets[k].radius, mark, mark_gen);
                for (int c : nets[k].footprint) ++occ[c];
            }
        }
        result.feasible = all;
        result.log.push_back({0, 0, total_cost()});
    } else {
        float pres = params.pres_fac_first;
        for (int it = 0; it < params.max_iters; ++it) {
            bool all = true;
            for (int k = 0; k < n; ++k) {
                auto& d = nets[k];
                for (int c : d.footprint) --occ[c];  // rip up
                d.footprint.clear();
                Congestion cong{dims, occ.data(), hist.data(), d.radius, pres, params.costs.step, false};
                const bool ok = route_one(k, d.blocked.data(), &cong);
                record(k, ok);
                if (!ok) {
                    all = false;
                    continue;
                }
                d.footprint = footprint_of(dims, trees[k]->cells(), d.radius, mark, mark_gen);
                for (int c : d.footprint) ++occ[c];
            }
            // overuse can only sit on footprints, so scan those instead of the grid
            int overused = 0;
            ++mark_gen;
            for (auto& d : nets)
                for (int c : d.footprint)
                    if (occ[c] > 1 && mark[c] != mark_gen) {
                        mark[c] = mark_gen;
                        ++overused;
                        hist[c] += params.hist_fac;
                    }
            result.log.push_back({it, overused, total_cost()});
            if (!all) break;  // a network that cannot be routed even through others will not recover
            if (overused == 0) {
                result.feasible = true;
                break;
            }
            pres *= params.pres_fac_mult;
        }

        if (result.feasible && params.cleanup) {
            for (int pass = 0; pass < 3; ++pass) {
                bool changed = false;
                for (int k = 0; k < n; ++k) {
                    auto& d = nets[k];
                    for (int c : d.footprint) --occ[c];
                    Congestion hard{dims, occ.data(), nullptr, d.radius, 0, params.costs.step, true};
                    std::optional<SteinerTree> keep = std::move(trees[k]);
                    const bool ok = route_one(k, d.blocked.data(), &hard);
                    if (ok && trees[k]->cost(nullptr, params.costs) < keep->cost(nullptr, params.costs) - 1e-4f) {
                        record(k, true);
                        d.footprint = footprint_of(dims, trees[k]->cells(), d.radius, mark, mark_gen);
                        changed = true;
                    } else {
                        trees[k] = std::move(keep);
                    }
                    for (int c : d.footprint) ++occ[c];
                }
                if (!changed) break;
            }
            result.log.push_back({-1, 0, total_cost()});
        }
    }

    result.expanded = astar.stats().expanded;
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return result;
}

std::vector<std::vector<uint8_t>> hard_blocked(Dims dims, const std::vector<uint8_t>& obstacles,
                                               const std::vector<uint8_t>& keep_out,
                                               const std::vector<NetSpec>& specs) {
    const int64_t N = dims.cells();
    const int n = int(specs.size());
    std::vector<std::vector<int>> endpoints(n);
    for (int k = 0; k < n; ++k) {
        endpoints[k].push_back(dims.index(specs[k].source));
        for (const Vec3& p : specs[k].outlets) endpoints[k].push_back(dims.index(p));
    }
    std::vector<std::vector<uint8_t>> out(n);
    for (int k = 0; k < n; ++k) {
        const int r = specs[k].radius;
        // connection zone: equipment within `radius` of the network's own endpoints does not demand clearance
        // (the nozzle is there); every other obstacle is grown by the radius
        std::vector<uint8_t> masked = obstacles;
        for (int e : endpoints[k]) for_box(dims, dims.coord(e), r, [&](int i) { masked[i] = 0; });
        std::vector<uint8_t> grown = dilate(dims, masked, r);
        for (int64_t i = 0; i < N; ++i) grown[i] = grown[i] | obstacles[i] | keep_out[i];
        for (int m = 0; m < n; ++m) {
            if (m == k) continue;
            for (int e : endpoints[m])
                for_box(dims, dims.coord(e), r + specs[m].radius, [&](int i) { grown[i] = 1; });
        }
        out[k] = std::move(grown);
    }
    return out;
}

void distance_field(Dims dims, const uint8_t* blocked, int goal, float* out) {
    const int64_t N = dims.cells();
    const float inf = std::numeric_limits<float>::infinity();
    std::fill(out, out + N, inf);
    std::vector<int> queue;
    queue.reserve(1 << 16);
    out[goal] = 0;
    queue.push_back(goal);
    auto neighbours = [&](int c, auto&& fn) {
        const Vec3 p = dims.coord(c);
        for (int d = 0; d < 6; ++d) {
            const Vec3 q{p.x + kDX[d], p.y + kDY[d], p.z + kDZ[d]};
            if (dims.inside(q)) fn(dims.index(q));
        }
    };
    for (size_t head = 0; head < queue.size(); ++head) {
        const int c = queue[head];
        neighbours(c, [&](int n) {
            if (!blocked[n] && out[n] == inf) {
                out[n] = out[c] + 1;
                queue.push_back(n);
            }
        });
    }
    for (int64_t c = 0; c < N; ++c) {
        if (!blocked[c] || c == goal) continue;
        float best = inf;
        neighbours(int(c), [&](int n) {
            if (!blocked[n] || n == goal) best = std::min(best, out[n]);
        });
        out[c] = best + 1;
    }
}

// ---------------------------------------------------------------- check

Violations check(Dims dims, const std::vector<uint8_t>& obstacles, const std::vector<uint8_t>& keep_out,
                 const std::vector<NetSpec>& specs, const SolveResult& result) {
    Violations v;
    const int64_t N = dims.cells();
    std::vector<uint8_t> occ(N, 0);
    std::vector<uint32_t> mark(N, 0);
    uint32_t gen = 0;
    for (size_t k = 0; k < specs.size(); ++k) {
        const auto& spec = specs[k];
        const auto& net = result.nets[k];
        std::vector<int> endpoints{dims.index(spec.source)};
        for (auto& p : spec.outlets) endpoints.push_back(dims.index(p));
        if (!net.routed) {
            v.disconnected += int(spec.outlets.size());
            continue;
        }
        std::unordered_map<int, int> in_net;
        for (int c : net.cells) in_net[c] = 1;
        for (size_t i = 1; i < endpoints.size(); ++i) v.disconnected += !in_net.count(endpoints[i]);
        std::unordered_map<int, int> zone;  // connection zones
        for (int e : endpoints) for_box(dims, dims.coord(e), spec.radius, [&](int i) { zone[i] = 1; });
        for (int c : net.cells) {
            v.in_obstacle += obstacles[c] != 0;
            const bool endpoint = std::find(endpoints.begin(), endpoints.end(), c) != endpoints.end();
            v.in_keep_out += keep_out[c] != 0 && !endpoint;
            bool clash = false;
            for_box(dims, dims.coord(c), spec.radius,
                    [&](int i) { clash = clash || (obstacles[i] && !zone.count(i)); });
            v.clearance += clash;
        }
        for (int c : footprint_of(dims, net.cells, spec.radius, mark, gen)) ++occ[c];
    }
    for (int64_t i = 0; i < N; ++i) v.overlap += occ[i] > 1;
    return v;
}

}  // namespace pr
