# pipe_routing

A prototype of **3D utility pipe routing** of the kind fab piping poses. Several networks run from a source
to many outlets. They avoid structure and existing equipment, keep clearance, use few fittings, and must not
collide with each other.

The core is written in **C++17**: bend-aware A\*, Steiner trees with rip-up improvement, PathFinder-style
negotiated congestion, and a design-rule checker. It has Python bindings (pybind11). On the GPU,
obstacle-aware distance fields for all outlets are computed in one batched pass, either by **CUDA kernels**
written for this (a frontier BFS and a wavefront) or by a **PyTorch** version, and handed to the C++ search
as its heuristic. A pure-Python
implementation of the same single-connection search is kept as a reference, and the tests check the C++ core
against it.

![10 networks x 20 outlets in a 70 m x 45 m hall](demo_large.png)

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
- Four ways to compute it, all with identical output (tested against each other):
  - `_core.distance_field`: plain BFS in C++ on one CPU core, O(cells).
  - `pipe_routing.gpu.distance_fields`: a batched wavefront in PyTorch, `d = min(d, neighbour d + 1)` over a
    `[outlets, x, y, z]` tensor. Fully data-parallel, but O(cells × longest distance) work, and each step is
    several separate tensor operations.
  - `_core.distance_field_cuda(..., method="wavefront")`: the same relaxation as one CUDA kernel per pass,
    in place on int32 distances. A thread may already see a neighbour's new value from the same pass, so it
    needs fewer passes than levels; every cell has one writer and values only decrease, so the result is exact
    whatever the thread order.
  - `_core.distance_field_cuda(..., method="bfs")`: level-synchronous frontier BFS. One thread per frontier
    cell; a neighbour is claimed with `atomicCAS(kInf → level + 1)` and only the winner appends it to the
    next frontier (`atomicAdd` on its size), so each cell is expanded once: O(cells) work, one launch per level.
  - All goals of a network go in one launch (`[goals × cells]` grid-stride loops), so a GPU stays busy even
    when each frontier is small.
- The CUDA source (`cpp/src/field_cuda.cu`, kernels in `field_kernels.cuh`) also compiles as plain C++ with a
  small runtime stand-in (`cuda_emu.hpp`) that runs each launch's threads one by one in a shuffled order. The
  test `test_field_emulated` uses that to check the kernels and the host loop against the C++ BFS on machines
  without a GPU, also under AddressSanitizer/UBSan. It cannot find data races; the real-GPU tests compare
  every result with the C++ BFS too.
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

### Large hall

`python demo_large.py 4` (`2` for 0.25 m cells).
- 70 m × 45 m × 7 m: 126 columns, 30 tools (4.5 m square), 5 duct bands, 20 cable trays. That is 181
  obstacles, about 5× the demo scene below.
- Ten networks (the utility names are only labels), each feeding 20 of the 30 tools: 200 outlets in all, every
  network with its own spot on a tool's top.
- 0.25 m clearance, pipes only in the zone above 4 m, negotiated congestion with tree improvement, a fitting
  priced at 3 m of pipe.
- Timed on the i9-14900K described under Speed, single thread:

| cell size | grid cells | negotiation rounds | states expanded | time | result |
| --- | --- | --- | --- | --- | --- |
| 0.25 m | 1,411,200 | 7 | 14,585,697 | 5.2 s | 2,708 m of pipe, 293 elbows, 190 tees, 0 violations |
| 0.125 m | 11,289,600 | 7 | 49,011,026 | 46.8 s | 2,634 m of pipe, 269 elbows, 190 tees, 0 violations |

- The demo scene's 12 outlets take 0.28 s at 12.3M cells; here 200 outlets compete for the same ceiling
  space, so negotiation reroutes them over 7 rounds (11,121 overused cells in the first round, 0 in the last,
  at 0.25 m).
- Tree improvement is about half of the time: on the cloud VM at 0.25 m, 7.8 s with it and 3.7 s without, for a
  1.2 % cheaper layout.
- The distance-field heuristic does not help in this open hall (14,585,697 → 14,552,019 states at 0.25 m):
  Manhattan distance is already close when walls rarely force detours.

### Demo scene

`python demo.py`.

![demo](demo.png)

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

All numbers below are from one run of `python bench.py` on one machine: Intel i9-14900K (C++ and Python on
a single core), NVIDIA RTX 4080 SUPER, Windows 11, MSVC 2022, CUDA 12.9, PyTorch 2.14 (CUDA 12.6 build).

Python and C++ run the same single-connection search and must return the same optimal cost (the script
asserts it):

| case | grid cells | Python | C++ | speed-up |
| --- | --- | --- | --- | --- |
| random 30 % clutter 40×40×10 | 16,000 | 0.19 s | 0.0046 s | 42× |
| random 30 % clutter 64×64×16 | 65,536 | 0.69 s | 0.015 s | 45× |
| random 30 % clutter 96×96×24 | 221,184 | 3.76 s | 0.082 s | 46× |

Full C++ solve of the demo scene at finer resolution: two networks, six outlets each, clearance 1 cell,
negotiated, with tree improvement. All runs have 0 violations.

| cell size | grid cells | states expanded | time |
| --- | --- | --- | --- |
| 0.25 m | 192,000 | 5,627 | 0.01 s |
| 0.125 m | 1,536,000 | 20,579 | 0.04 s |
| 0.0625 m | 12,288,000 | 75,214 | 0.28 s |

Distance-field heuristic, single connection through serpentine bays (walls with one opening each, alternating
sides):

| grid cells | Manhattan: states, time | field: states, time | field by C++ BFS | field by torch (GPU) |
| --- | --- | --- | --- | --- |
| 24,000 | 94,845, 0.010 s | 51,364, 0.006 s | < 0.001 s | 0.026 s |
| 192,000 | 845,427, 0.103 s | 254,875, 0.035 s | 0.002 s | 0.054 s |
| 1,536,000 | 7,117,375, 0.99 s | 1,014,913, 0.18 s | 0.020 s | 0.113 s |

- At 1.5M cells the field cuts expanded states 7× and the search time 5.5×.
- Including the C++ BFS, the whole connection is 0.99 s → 0.20 s.
- On the demo fab scene the gain is small (20,579 → 14,795 states at 1.5M cells), because walls there rarely
  force detours and Manhattan distance is already close.

The field alone, at larger sizes and with all six outlets of a network at once. CUDA times are GPU time with
the grid already on the device (CUDA events); in brackets, wall time including allocation and copies. All
four results are asserted identical.

| case | cells × goals | C++ BFS | torch wavefront | CUDA wavefront | CUDA BFS | passes / levels |
| --- | --- | --- | --- | --- | --- | --- |
| serpentine bays | 1.54M × 1 | 0.020 s | 0.108 s | 0.016 s [0.018] | 0.017 s [0.019] | 912 / 1,123 |
| serpentine bays | 12.3M × 1 | 0.182 s | 4.30 s | 0.150 s [0.162] | 0.042 s [0.053] | 1,360 / 2,283 |
| fab scene, PCW grid | 1.54M × 6 | 0.068 s | 0.434 s | 0.018 s [0.024] | 0.009 s [0.016] | 208 / 327 |
| fab scene, PCW grid | 12.3M × 6 | 0.588 s | 7.75 s | 0.301 s [0.364] | 0.044 s [0.105] | 384 / 655 |

What the numbers say:
- **Work efficiency decides it, not parallelism alone.** The wavefront relaxes every cell on every pass; the
  frontier BFS touches each cell once. At 12.3M cells × 6 outlets the CUDA BFS is 6.9× faster than the CUDA
  wavefront and 13× faster than the single-core C++ BFS (5.6× counting copies).
- **The PyTorch wavefront is the slowest option, even on the GPU.** Each step is a pad, six slices, several
  `minimum`s and a `where`, each a separate kernel with its own temporary tensor, and it is Jacobi-style (out of
  place), so it needs at least as many steps as the longest distance. The fused in-place CUDA kernel is 29×
  faster at 12.3M cells, and on a CPU core the plain C++ BFS still beats the torch version on the GPU.
- **Small grids are launch-bound.** At 1.5M cells with one goal the BFS has 1,123 levels and takes 17 ms,
  about 15 µs per level: each level is a launch plus a 8-byte copy of the frontier size back to the host. That
  is no faster than the C++ BFS. With all six outlets of the fab scene in one launch (327 levels, six times
  the work per level), the same 1.5M-cell size runs 7.7× faster than the C++ BFS (0.068 s → 0.009 s).
- Next steps not done here: keep the level loop on the device (one persistent kernel, or a CUDA graph
  re-launched without host syncs), and a direction-optimizing (bottom-up) BFS for wide frontiers.

**Performance decisions**

- **The first version spent most of its time on whole-grid passes, not search.** At 12.3M cells it took
  3.55 s while expanding only 75k states. Three changes brought it to 0.67 s (both measured on the Linux
  cloud VM used during development; 0.28 s on the machine above):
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
pip install .            # builds the C++ extension with CMake (scikit-build-core + pybind11);
                         # the CUDA kernels too if CMake finds nvcc (-DPR_CUDA=OFF to skip)
pip install pytest
pip install torch        # optional: the PyTorch fields (CUDA or Apple MPS if available, else CPU)
python -m pytest -q      # 73 tests: C++ vs Python on 360 random searches, fields keep optimality, all field
                         # implementations agree, layouts, rules (CUDA / torch tests skip when absent)
python demo.py           # table + demo.png
python demo_large.py 4   # 10 networks x 200 outlets, 11.3M cells, demo_large.png
python bench.py          # Python vs C++, scaling, and the distance-field heuristic

# C++ only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/test_router      # C++ tests (also run clean under -fsanitize=address,undefined)
./build/test_field_emulated  # the CUDA code compiled for the CPU, checked against the C++ BFS (no GPU needed)
./build/bench 8          # scaling benchmark, scales 1..8
```

## Layout

```
cpp/include/pipe_routing/router.hpp   API: AStar, SteinerTree, solve(), check()
cpp/src/router.cpp                    implementation
cpp/src/bindings.cpp                  pybind11 module pipe_routing._core
cpp/src/field_kernels.cuh             CUDA kernels: wavefront pass, frontier BFS level, finalize
cpp/src/field_cuda.cu                 their host side (also builds for the CPU with -DPR_EMULATE)
cpp/src/cuda_emu.hpp                  the CPU stand-in for the CUDA runtime used by that build
cpp/tests/test_router.cpp             C++ tests (no framework)
cpp/tests/test_field_emulated.cpp     CUDA field code on the CPU vs the C++ BFS
cpp/bench/bench.cpp                   C++ scaling benchmark
pipe_routing/router.py                pure-Python reference (single connection, greedy tree, sequential)
pipe_routing/scene.py                 the demo scene at any resolution
pipe_routing/gpu.py                   batched distance fields in PyTorch (CUDA / MPS / CPU)
```

On Windows the CUDA build was done from a VS 2022 x64 developer prompt with `CMAKE_GENERATOR=Ninja` and
`CUDACXX` pointing at CUDA 12.9's `nvcc.exe`; `pip install --no-build-isolation .` then picks it up.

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
