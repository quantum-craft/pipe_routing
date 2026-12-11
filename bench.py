"""Python reference vs C++ core on the same single connections, then C++ full solves at higher resolution.

Run:  python bench.py
"""

from __future__ import annotations

import time

import numpy as np

from pipe_routing import RouteCost, _core, route, scene

PY_TIME_LIMIT_SCALE = 3  # the pure-Python search gets slow beyond this


def timed(fn, repeat=1):
    best = float("inf")
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


def single_connections():
    print("Single connection, same search in both languages (optimal cost must match)")
    print(f"{'case':34s} {'cells':>10s} {'cost py':>9s} {'cost c++':>9s} {'py s':>8s} {'c++ s':>8s} {'speed-up':>9s}")
    rng = np.random.default_rng(1)
    cases = []
    for s in (1, 2, 3, 4):
        sc = scene.build(s)
        blocked = sc.obstacles | sc.keep_out
        src = sc.nets[0]["source"]
        far = max(sc.nets[1]["outlets"], key=lambda o: abs(o[0] - src[0]) + abs(o[1] - src[1]))
        blocked[src] = blocked[far] = False
        cases.append((f"fab scene x{s}, source to far outlet", blocked, src, far, 6.0 * s))
    for n in (40, 64, 96):  # random clutter: the heuristic is weak, so many more states are expanded
        b = rng.random((n, n, n // 4)) < 0.3
        a, g = (0, 0, 0), (n - 1, n - 1, n // 4 - 1)
        b[a] = b[g] = False
        cases.append((f"random 30% clutter {n}x{n}x{n // 4}", b, a, g, 4.0))
    for name, blocked, a, g, bend in cases:
        router = _core.Router(blocked.shape)  # workspace allocated once, reused like inside solve()
        cpp, t_cpp = timed(lambda: router.route(blocked, [a], g, bend=bend), repeat=3)
        if blocked.size <= 60 * 40 * 10 * PY_TIME_LIMIT_SCALE**3:
            py, t_py = timed(lambda: route(blocked, [(a, -1)], g, RouteCost(bend_penalty=bend)))
            same = (py is None and cpp is None) or (py is not None and cpp is not None and abs(py.cost - cpp["cost"]) < 1e-3)
            assert same, (name, py and py.cost, cpp and cpp["cost"])
            py_cost = "none" if py is None else f"{py.cost:.0f}"
            py_t = f"{t_py:8.3f}"
            ratio = f"{t_py / t_cpp:8.0f}x"
        else:
            py_cost, py_t, ratio = "-", "       -", "        -"
        cpp_cost = "none" if cpp is None else f"{cpp['cost']:.0f}"
        print(f"{name:34s} {blocked.size:10d} {py_cost:>9s} {cpp_cost:>9s} {py_t} {t_cpp:8.4f} {ratio}")


def full_solves():
    print("\nFull solve in C++: two networks x 6 outlets, clearance 1 cell, negotiated, tree improvement")
    print(f"{'scale':>5s} {'cell':>7s} {'cells':>11s} {'states':>9s} {'iters':>5s} {'time s':>7s} {'violations':>10s}")
    for s in (2, 3, 4, 6, 8):
        sc = scene.build(s, radius=1)
        r = _core.solve(sc.obstacles, sc.keep_out, sc.nets, bend=6.0 * s)
        print(f"{s:5d} {sc.cell_m:6.3f}m {sc.obstacles.size:11d} {r['expanded']:9d} {len(r['log']):5d} "
              f"{r['seconds']:7.2f} {r['violations']['total']:10d}")


def bays(nx, ny, nz, gap=4):
    """Walls between bays with one opening each, alternating sides: routes must snake through."""
    b = np.zeros((nx, ny, nz), dtype=bool)
    for i, x in enumerate(range(nx // 6, nx, nx // 6)):
        b[x, :, :] = True
        ys = slice(0, gap) if i % 2 == 0 else slice(ny - gap, ny)
        b[x, ys, : nz // 2] = False
    return b


def heuristic_fields():
    """Obstacle-aware distance fields as the A* heuristic, computed by C++ BFS (CPU) and PyTorch (GPU if any)."""
    try:
        from pipe_routing.gpu import distance_fields, pick_device
    except ImportError:
        print("\n(PyTorch not installed: skipping the distance-field heuristic)")
        return
    dev = pick_device()
    print(f"\nDistance-field heuristic on serpentine bays (same optimal cost asserted); torch device = {dev}")
    print(f"{'grid':>12s} {'cells':>10s} {'manhattan: states':>18s} {'time':>7s} {'field: states':>14s} {'time':>7s} "
          f"{'BFS c++':>8s} {'wave torch':>10s} {'steps':>6s}")
    for nx, ny, nz in [(60, 40, 10), (120, 80, 20), (240, 160, 40)]:
        b = bays(nx, ny, nz)
        a, g = (0, ny // 2, 1), (nx - 1, ny // 2, 1)
        router = _core.Router(b.shape)
        plain, t_plain = timed(lambda: router.route(b, [a], g, bend=6.0), repeat=2)
        field_cpu, t_bfs = timed(lambda: _core.distance_field(b, [g]), repeat=2)
        (field_t, steps), t_wave = timed(lambda: distance_fields(b, [g]), repeat=2)
        assert np.array_equal(field_cpu, field_t)
        fast, t_fast = timed(lambda: router.route(b, [a], g, bend=6.0, dist_to_goal=field_cpu[0]), repeat=2)
        assert abs(plain["cost"] - fast["cost"]) < 1e-3
        print(f"{nx}x{ny}x{nz:<4d} {b.size:10d} {plain['expanded']:18d} {t_plain:7.3f} {fast['expanded']:14d} "
              f"{t_fast:7.3f} {t_bfs:8.3f} {t_wave:10.3f} {steps:6d}")


if __name__ == "__main__":
    single_connections()
    full_solves()
    heuristic_fields()
