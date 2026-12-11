// Bend-aware 3D pipe routing on a voxel grid — C++ core.
//
// Layers, bottom up:
//   AStar        one connection; state = (cell, incoming direction[, elbows used])
//   SteinerTree  one network: source + outlets as a rooted tree, greedy build + rip-up improvement
//   solve()      several networks: sequential (fixed order) or negotiated congestion (PathFinder)
//
// Grid layout matches a C-ordered numpy array a[x, y, z]: index = (x * ny + y) * nz + z.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <unordered_map>
#include <string>
#include <vector>

namespace pr {

struct Vec3 {
    int x = 0, y = 0, z = 0;
    bool operator==(const Vec3& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct Dims {
    int nx = 0, ny = 0, nz = 0;
    int64_t cells() const { return int64_t(nx) * ny * nz; }
    int index(Vec3 p) const { return (p.x * ny + p.y) * nz + p.z; }
    Vec3 coord(int i) const { return {i / (ny * nz), (i / nz) % ny, i % nz}; }
    bool inside(Vec3 p) const { return p.x >= 0 && p.x < nx && p.y >= 0 && p.y < ny && p.z >= 0 && p.z < nz; }
};

constexpr int kNoDir = 6;  // directions 0..5 = +x -x +y -y +z -z; 6 = "no incoming direction" (tee / source)

struct Costs {
    float step = 1.0f;     // cost of one cell of pipe
    float bend = 4.0f;     // cost of one elbow
    int max_bends = -1;    // hard elbow limit per connection; -1 = none
};

struct Route {
    std::vector<int> cells;  // flat indices, start -> goal
    int length = 0;          // segments
    int bends = 0;
    float cost = 0;
};

// PathFinder congestion seen by one network's centerline, evaluated only at cells the search visits.
// Entering cell c costs (step + H) * (1 + pres * P) - step on top of the step, where P is the largest
// number of other footprints and H the largest history cost within `radius` of c.
struct Congestion {
    Dims dims;
    const uint8_t* occ = nullptr;  // footprints covering each cell (this network's own already removed)
    const float* hist = nullptr;   // history cost per cell; may be null
    int radius = 0;
    float pres = 0;
    float step = 1;
    bool hard = false;             // cleanup mode: any foreign footprint within radius is an obstacle

    float extra(int cell) const;   // >= 0
    bool blocks(int cell) const;
};

struct SearchStats {
    int64_t expanded = 0;
    int64_t pushed = 0;
};

// Reusable A* workspace. Arrays are sized once per grid; a generation stamp replaces clearing them
// between searches, which matters when a Steiner tree runs one search per outlet.
class AStar {
public:
    explicit AStar(Dims dims, int max_bends_capacity = 0);

    // blocked: one byte per cell (non-zero = cannot enter; the goal may be entered anyway).
    // cong:    optional congestion field; nullptr = none.
    // starts:  cells the route may leave from, in any direction (a branch off the tree).
    // start_costs: cost already paid by leaving from each start (the fitting it adds); empty = all 0.
    // forbid:  extra cells that cannot be entered for this search only.
    // dist_to_goal: optional per-cell lower bound on the number of steps to the goal (for example an
    //          obstacle-aware BFS distance field computed on the GPU); +inf marks cells that cannot reach it.
    //          It replaces Manhattan distance in the heuristic, so the search stays optimal.
    std::optional<Route> search(const uint8_t* blocked, const Congestion* cong, const std::vector<int>& starts,
                                int goal, const Costs& costs, const std::vector<int>& forbid = {},
                                const std::vector<float>& start_costs = {}, const float* dist_to_goal = nullptr);

    const SearchStats& stats() const { return stats_; }
    const Dims& dims() const { return dims_; }

private:
    // calloc/malloc rather than std::vector: the OS hands out zeroed pages lazily, so memory grows with the
    // cells a search actually touches, not with the grid. The generation stamp makes g/parent valid.
    template <typename T>
    using Buffer = std::unique_ptr<T[], decltype(&std::free)>;
    void ensure_capacity(int bends_dim);
    Dims dims_;
    int bends_dim_ = 0;
    int64_t capacity_ = 0;
    Buffer<float> g_{nullptr, &std::free};
    Buffer<int32_t> parent_{nullptr, &std::free};
    Buffer<uint32_t> stamp_{nullptr, &std::free};
    Buffer<uint32_t> forbid_stamp_{nullptr, &std::free};
    uint32_t generation_ = 0;
    SearchStats stats_;
};

// One network as a rooted tree. Fittings are counted from the geometry, not from how the tree was built:
// a node with one child is an elbow if the child turns; a node with k >= 2 children holds k - 1 branch
// fittings (a tee, a cross). Every fitting costs Costs::bend. The source is a header and costs nothing.
struct TreeNode {
    int cell;
    int parent;     // cell index, -1 for the source
    int dir;        // direction from parent to this cell, kNoDir for the source
};

class SteinerTree {
public:
    SteinerTree(Dims dims, int source, std::vector<int> outlets);

    // Greedy build: connect the outlet nearest the tree (Manhattan) with a multi-source A* from all tree
    // cells. Outlets are pipe ends: never a start, never passed through. Returns false if one fails.
    bool build(AStar& astar, const uint8_t* blocked, const Congestion* cong, const Costs& costs);

    // Rip-up and reconnect: remove one outlet's own branch, reconnect it to the rest of the tree, keep the
    // change if the tree got cheaper. Repeats over all outlets until a pass changes nothing.
    // Returns the number of accepted improvements.
    int improve(AStar& astar, const uint8_t* blocked, const Congestion* cong, const Costs& costs,
                int max_passes = 5);

    float cost(const Congestion* cong, const Costs& costs) const;  // what the tree costs under this field
    // Optional distance fields, one per outlet in outlet order (see AStar::search, dist_to_goal).
    void set_fields(std::vector<const float*> fields) { fields_ = std::move(fields); }

    int length() const;
    int elbows() const;
    int tees() const;    // branch fittings (a cross counts as two)
    std::vector<int> cells() const;
    std::vector<std::pair<int, int>> edges() const;  // (parent, child) pairs for drawing
    int source() const { return source_; }
    const std::vector<int>& outlets() const { return outlets_; }
    bool complete() const;

private:
    void add_route(const Route& r);
    std::vector<int> remove_branch(int outlet);       // returns removed cells (outlet first)
    // where a new branch may leave from, what leaving there adds in fittings, and what it may not enter
    void search_inputs(int goal, const Costs& costs, std::vector<int>& starts, std::vector<float>& start_costs,
                       std::vector<int>& forbid) const;
    std::optional<Route> connect(AStar& astar, const uint8_t* blocked, const Congestion* cong, const Costs& costs,
                                 int goal) const;

    Dims dims_;
    int source_;
    std::vector<int> outlets_;
    std::vector<TreeNode> nodes_;               // dense storage
    std::unordered_map<int, int32_t> slot_;     // cell -> index in nodes_ (trees are tiny next to the grid)
    std::unordered_map<int, int32_t> children_; // cell -> number of children
    std::vector<const float*> fields_;
    bool in_tree(int cell) const { return slot_.count(cell) != 0; }
    int child_count(int cell) const;
};

// Several networks.
struct NetSpec {
    std::string name;
    Vec3 source;
    std::vector<Vec3> outlets;
    int radius = 0;   // clearance in cells (Chebyshev): the pipe's footprint is its centerline grown by radius
};

struct SolveParams {
    Costs costs;
    bool negotiated = true;       // false = sequential: each finished network becomes a hard obstacle
    bool improve_trees = true;    // run SteinerTree::improve after each build
    int max_iters = 40;           // negotiated only
    float pres_fac_first = 0.5f;  // weight of present overlap, first iteration
    float pres_fac_mult = 1.6f;   // growth per iteration
    float hist_fac = 1.0f;        // added to a cell's history cost each iteration it is overused
    bool cleanup = true;          // negotiated only: once feasible, reroute each network with the others fixed
                                  // and no history cost; keep it only if cheaper (removes leftover detours)
    // Optional distance fields: fields[k][j] is a grid of steps to outlet j of network k, computed on the
    // network's hard-blocked grid (see hard_blocked); empty = Manhattan heuristic.
    std::vector<std::vector<const float*>> fields;
};

struct NetResult {
    std::string name;
    bool routed = false;
    int length = 0;
    int elbows = 0;
    int tees = 0;
    float cost = 0;  // length * step + (elbows + tees) * bend, without congestion
    std::vector<int> cells;
    std::vector<std::pair<int, int>> edges;
};

struct IterLog {
    int iteration;       // -1 marks the cleanup pass
    int overused_cells;  // cells inside more than one network's footprint
    float total_cost;    // sum of NetResult::cost
};

struct SolveResult {
    std::vector<NetResult> nets;
    std::vector<IterLog> log;
    bool feasible = false;   // every network routed and no footprint overlap
    int64_t expanded = 0;    // A* states expanded in total
    double seconds = 0;
};

// obstacles: physical objects (grown by each network's radius).
// keep_out: zoning rules (not grown), e.g. "pipes stay in the ceiling zone".
SolveResult solve(Dims dims, const std::vector<uint8_t>& obstacles, const std::vector<uint8_t>& keep_out,
                  const std::vector<NetSpec>& nets, const SolveParams& params);

// Independent design-rule check of a finished layout.
struct Violations {
    int in_obstacle = 0;       // centerline cell inside a physical obstacle
    int clearance = 0;         // footprint touches an obstacle outside a network's own connection zone
    int in_keep_out = 0;
    int overlap = 0;           // cells inside two networks' footprints
    int disconnected = 0;      // outlets not reached
    int total() const { return in_obstacle + clearance + in_keep_out + overlap + disconnected; }
};
Violations check(Dims dims, const std::vector<uint8_t>& obstacles, const std::vector<uint8_t>& keep_out,
                 const std::vector<NetSpec>& nets, const SolveResult& result);

// The hard-blocked grid each network routes on: physical obstacles grown by its radius (except in its
// own connection zones), keep-out, and the other networks' endpoints grown by both radii.
std::vector<std::vector<uint8_t>> hard_blocked(Dims dims, const std::vector<uint8_t>& obstacles,
                                               const std::vector<uint8_t>& keep_out,
                                               const std::vector<NetSpec>& nets);

// CPU baseline for the GPU distance fields: plain BFS from `goal` through free cells, O(cells).
// Same output convention as pipe_routing.gpu.distance_fields (+inf = cannot reach; blocked cells get
// 1 + their best free neighbour).
void distance_field(Dims dims, const uint8_t* blocked, int goal, float* out);

// Box (Chebyshev) dilation of a byte grid by r cells; separable, O(cells * r).
std::vector<uint8_t> dilate(Dims dims, const std::vector<uint8_t>& src, int r);

}  // namespace pr
