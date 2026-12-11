# pipe_routing

A prototype of **3D utility pipe routing** of the kind fab piping poses. Several networks run from a source
to many outlets. They avoid structure and existing equipment, keep clearance, use few fittings, and must not
collide with each other.

The core is written in **C++17**: bend-aware A\*, Steiner trees with rip-up improvement, PathFinder-style
negotiated congestion, and a design-rule checker. It has Python bindings (pybind11). An optional
**PyTorch** module computes obstacle-aware distance fields for all outlets in one batched GPU pass and hands
them to the C++ search as its heuristic. A pure-Python
implementation of the same single-connection search is kept as a reference, and the tests check the C++ core
against it.

![demo](demo.png)

## Method

**One connection: A\* over (cell, incoming direction).**
- Cost = `length × step + elbows × fitting`. With the direction in the state, elbow cost is exact, and the
  search can trade a longer run for fewer elbows.
- The heuristic is Manhattan distance plus a lower bound on the elbows still needed (the number of axes left
  to travel, minus one if the pipe already heads the right way along one of them). It never overestimates, so
  the result is optimal.
- `max_bends` adds the elbow count to the state, so an elbow limit is a hard constraint.

**One network: Steiner tree.**
- The tree is grown greedily. Each step reaches the nearest unconnected outlet with a multi-source A\* that
  starts from every tree cell.
- Fittings are counted from the finished geometry: a node with one child that turns is an elbow, and a node
  with *k* ≥ 2 children holds *k* − 1 branch fittings (a tee, a cross).
- Each start cell is priced with exactly the fitting that branching there adds. A branch off a straight run
  costs a tee; a branch off an elbow costs nothing, because the elbow just becomes a tee. So the search cost
  equals the tree's cost increment, and the code checks this invariant on every branch.
- Rip-up and reconnect: remove one outlet's own branch, reconnect it to the rest of the tree, and keep the
  change only if the tree is cheaper. Greedy order often attaches an early outlet badly before the tree has
  grown near it. In tests on 60 random scenes, this improved the tree in 23.

**Several networks: negotiated congestion (PathFinder, from FPGA routing).**
- Every network is ripped up and rerouted each iteration. A cell another network occupies costs
  `(step + history) × (1 + pres × overlap)`.
- The present-overlap weight grows each iteration, and cells that stay overused build up history cost. The
  networks that have alternatives move away, and the ones that don't keep the space.
- Once there is no overlap, a cleanup pass reroutes each network with the others fixed and no history, and
  keeps the result only if it is cheaper. This removes detours left over from the history cost.
- The baseline it is compared with is sequential routing, where each finished network becomes an obstacle.

**Heuristic from distance fields (CPU BFS or GPU).**
- A\* is sequential, but its heuristic can be computed in parallel. For each outlet, the exact number of
  steps from every cell through free space is a much tighter lower bound than Manhattan distance when walls
  force detours, and it marks cells that cannot reach the outlet at all, which the search then skips.
- Elbows are bounded separately and added on top, so the search stays optimal; the tests check that costs
  are identical with and without the field.
- Two ways to compute it, with identical output (tested):
  - `_core.distance_field`: plain BFS in C++, O(cells).
  - `pipe_routing.gpu.distance_fields`: a batched wavefront in PyTorch, `d = min(d, neighbour d + 1)` over a
    `[outlets, x, y, z]` tensor. It is fully data-parallel but does O(cells × longest distance) work, so
    whether it beats the CPU BFS depends on the GPU; a frontier-based GPU BFS would do O(cells) work.
- A field is computed once per outlet and reused by every search to that outlet: building the tree, the
  improvement passes, and every negotiation iteration.

**Clearance and rules.**
- Each network has a clearance radius. Physical obstacles are grown by it. The pipe's *footprint* is its
  centerline grown by the radius, and two footprints may not overlap.
- Near a network's own endpoints there is a connection zone where clearance to equipment is not required,
  because the nozzle is there.
- Zoning rules (for example "pipes run in the ceiling zone") are a separate `keep_out` grid that is not grown.
- `check()` independently re-verifies a finished layout: obstacles, clearance, keep-out, overlap, and that
  every outlet is connected.

## Results

### Demo scene

`python demo.py`.
- 30 m × 20 m × 5 m.
- Columns every 5 m, six process tools, a duct band, four cable trays.
- Pipes run in the ceiling zone and only drop vertically above an outlet.
- Two networks, process cooling water (PCW) and ultrapure water (UPW), six outlets each, 0.25 m clearance.
- A fitting is priced at 3 m of pipe.

| cells | method | PCW | UPW | total cost (m) | violations |
| --- | --- | --- | --- | --- | --- |
| 0.25 m | sequential, PCW first | 60.5 m, 3 elbows, 5 tees | 59.8 m, 9 elbows, 5 tees | 186.2 | 0 |
| 0.25 m | sequential, UPW first | 59.0 m, 6 elbows, 5 tees | 59.5 m, 6 elbows, 5 tees | 184.5 | 0 |
| 0.25 m | negotiated (either order) | 59.0 m, 6 elbows, 5 tees | 59.5 m, 6 elbows, 5 tees | 184.5 | 0 |
| 0.167 m | sequential, PCW first | 60.0 m, 5 elbows, 5 tees | 60.5 m, 7 elbows, 5 tees | 186.5 | 0 |
| 0.167 m | sequential, UPW first | 58.7 m, 6 elbows, 5 tees | 59.0 m, 6 elbows, 5 tees | 183.7 | 0 |
| 0.167 m | negotiated (either order) | 59.8 m, 4 elbows, 5 tees | 60.5 m, 7 elbows, 5 tees | 183.3 | 0 |

- Sequential results depend on which network goes first.
- Negotiation gave the same layout from either order here.
- At 0.25 m cells, negotiation matched the better order; at 0.167 m it beat both.
- It is a heuristic, though: on the coarse 0.5 m version of this scene, without clearance, the better
  sequential order was cheaper than negotiation (339 vs 355 in cost units).
- Running several orders and keeping the best is cheap at these speeds.

The C++ tests include a small case where routing order decides feasibility:
- Two networks compete for one gap. Network A has a cheap detour; B has none.
- Sequential with A first walls B off.
- Negotiation finds the optimal layout (cost 52) from either order.

### Speed

`python bench.py`, single thread. Python and C++ run the same single-connection search and must return the
same optimal cost (the script asserts it):

| case | grid cells | Python | C++ | speed-up |
| --- | --- | --- | --- | --- |
| random 30 % clutter 40×40×10 | 16,000 | 0.28 s | 0.009 s | 31× |
| random 30 % clutter 64×64×16 | 65,536 | 1.04 s | 0.032 s | 33× |
| random 30 % clutter 96×96×24 | 221,184 | 6.98 s | 0.21 s | 33× |

Full C++ solve of the demo scene at finer resolution: two networks, six outlets each, clearance 1 cell,
negotiated, with tree improvement. All runs have 0 violations.

| cell size | grid cells | states expanded | time |
| --- | --- | --- | --- |
| 0.25 m | 192,000 | 5,627 | 0.01 s |
| 0.125 m | 1,536,000 | 20,579 | 0.12 s |
| 0.0625 m | 12,288,000 | 75,214 | 0.67 s |

Distance-field heuristic, single connection through serpentine bays (walls with one opening each, alternating
sides). The torch timings below are on CPU; GPU numbers are still to be measured.

| grid cells | Manhattan: states, time | field: states, time | field by C++ BFS | field by torch (CPU) |
| --- | --- | --- | --- | --- |
| 24,000 | 94,845, 0.020 s | 51,364, 0.011 s | < 0.001 s | 0.037 s |
| 192,000 | 845,427, 0.198 s | 254,875, 0.072 s | 0.004 s | 0.30 s |
| 1,536,000 | 7,117,375, 2.18 s | 1,014,913, 0.39 s | 0.037 s | 4.7 s |

- At 1.5M cells the field cuts expanded states 7× and the search time 5.6×.
- Including the C++ BFS, the whole connection is 2.18 s → 0.43 s.
- On the demo fab scene the gain is small (20,579 → 14,795 states at 1.5M cells), because walls there rarely
  force detours and Manhattan distance is already close.

**Performance decisions**

- **The first version spent most of its time on whole-grid passes, not search.** At 12.3M cells it took
  3.55 s while expanding only 75k states. Three changes brought it to 0.67 s:
  - Congestion cost is computed only at the cells the search visits, instead of rebuilding a grid-sized cost
    array per network per iteration.
  - Overuse is counted over footprints, not over the grid.
  - Trees are stored in hash maps, because they are tiny next to the grid.
- **Search state lives in flat arrays indexed by `(cell × 7 + direction) × bends + used`,** with no hash maps.
  - A generation stamp makes clearing them between searches O(1).
  - They are allocated with `calloc`/`malloc`, so the OS hands out zeroed pages lazily and memory grows with
    the cells a search touches.
  - A Steiner tree runs one search per outlet on the same workspace.
- **`std::priority_queue`-style binary heap with lazy deletion** instead of decrease-key. Ties are broken
  toward deeper nodes.

## Build and run

```bash
pip install .            # builds the C++ extension with CMake (scikit-build-core + pybind11)
pip install pytest
pip install torch        # optional: GPU distance fields (CUDA or Apple MPS if available, else CPU)
python -m pytest -q      # 71 tests: C++ vs Python on 360 random searches, fields keep optimality, layouts, rules
python demo.py           # table + demo.png
python bench.py          # Python vs C++, scaling, and the distance-field heuristic

# C++ only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/test_router      # C++ tests (also run clean under -fsanitize=address,undefined)
./build/bench 8          # scaling benchmark, scales 1..8
```

## Layout

```
cpp/include/pipe_routing/router.hpp   API: AStar, SteinerTree, solve(), check()
cpp/src/router.cpp                    implementation
cpp/src/bindings.cpp                  pybind11 module pipe_routing._core
cpp/tests/test_router.cpp             C++ tests (no framework)
cpp/bench/bench.cpp                   C++ scaling benchmark
pipe_routing/router.py                pure-Python reference (single connection, greedy tree, sequential)
pipe_routing/scene.py                 the demo scene at any resolution
pipe_routing/gpu.py                   batched distance fields in PyTorch (CUDA / MPS / CPU)
```

## Limits (what a production router would add)

- **Geometry:** voxel grid with box (Chebyshev) clearance in whole cells. Production needs real pipe diameters
  and insulation, a sparse graph built on obstacle boundaries (Hanan grid / escape graph) or an octree instead
  of uniform cells, and smoothing to real fitting geometry.
- **Missing engineering rules:** no slope or drainage, support spacing, valve or maintenance access, material
  rules, or preferred elevations per system.
- **Tree:** greedy plus local improvement, so not optimal. On a reduced graph, an ILP/CP-SAT formulation could
  give an optimal tree or a bound to measure the gap.
- **Multiple networks:** negotiated congestion is a heuristic with no optimality guarantee; multi-start over
  orders is the cheap next step.
- **Input:** CAD/BIM geometry would be voxelized at a chosen resolution, with design rules turned into costs
  and hard constraints.

Built in December 2026 as a study prototype, not production code.
