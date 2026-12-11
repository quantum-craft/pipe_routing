"""The C++ core against the Python reference, plus layout checks on the demo scene."""

import numpy as np
import pytest

from pipe_routing import DIRS, RouteCost, _core, route, scene

pytestmark = pytest.mark.skipif(_core is None, reason="C++ core not built")


def _valid_path(blocked, cells, start, goal):
    assert tuple(cells[0]) == start and tuple(cells[-1]) == goal
    for a, b in zip(cells, cells[1:]):
        assert sum(abs(p - q) for p, q in zip(a, b)) == 1
    for c in cells[1:-1]:
        assert not blocked[tuple(c)]


@pytest.mark.parametrize("seed", range(40))
def test_same_optimal_cost_as_python(seed):
    rng = np.random.default_rng(seed)
    shape = tuple(int(v) for v in rng.integers(4, 14, size=3))
    blocked = rng.random(shape) < rng.uniform(0.0, 0.35)
    a = tuple(int(rng.integers(0, n)) for n in shape)
    g = tuple(int(rng.integers(0, n)) for n in shape)
    blocked[a] = blocked[g] = False
    router = _core.Router(shape)
    for bend in (0.0, 4.0, 7.5):
        for max_bends in (None, 1, 3):
            py = route(blocked, [(a, -1)], g, RouteCost(bend_penalty=bend, max_bends=max_bends))
            cpp = router.route(blocked, [a], g, bend=bend, max_bends=-1 if max_bends is None else max_bends)
            assert (py is None) == (cpp is None)
            if py is None:
                continue
            assert cpp["cost"] == pytest.approx(py.cost, abs=1e-3)
            _valid_path(blocked, cpp["cells"], a, g)
            assert cpp["length"] == len(cpp["cells"]) - 1
            assert cpp["cost"] == pytest.approx(cpp["length"] + cpp["bends"] * bend, abs=1e-3)
            if max_bends is not None:
                assert cpp["bends"] <= max_bends


def test_forbid_cells():
    blocked = np.zeros((5, 3, 1), dtype=bool)
    r = _core.astar_route(blocked, [(0, 1, 0)], (4, 1, 0), forbid=[(2, 1, 0)])
    assert r["length"] == 6 and (2, 1, 0) not in r["cells"]


@pytest.mark.parametrize("negotiated", [False, True])
@pytest.mark.parametrize("radius", [0, 1])
def test_demo_scene_is_clean(negotiated, radius):
    sc = scene.build(2, radius)
    r = _core.solve(sc.obstacles, sc.keep_out, sc.nets, negotiated=negotiated, bend=12.0)
    assert r["feasible"]
    assert r["violations"]["total"] == 0
    for net, spec in zip(r["nets"], sc.nets):
        cells = set(net["cells"])
        assert spec["source"] in cells and all(o in cells for o in spec["outlets"])
        # edges form one tree: every cell but the source has exactly one parent
        children = [e[1] for e in net["edges"]]
        assert len(children) == len(set(children)) == len(cells) - 1


def test_negotiation_does_not_depend_on_order_here():
    obs = np.zeros((15, 9, 1), dtype=bool)
    for y in range(9):
        if y not in (4, 8):
            obs[7, y, 0] = True
    keep = np.zeros_like(obs)
    a = {"name": "A", "source": (0, 5, 0), "outlets": [(14, 5, 0)]}
    b = {"name": "B", "source": (0, 3, 0), "outlets": [(14, 3, 0)]}
    assert not _core.solve(obs, keep, [a, b], negotiated=False)["feasible"]  # A first walls B off
    for order in ([a, b], [b, a]):
        r = _core.solve(obs, keep, order)
        assert r["feasible"] and r["log"][-1][2] == 52


@pytest.mark.parametrize("seed", range(15))
def test_distance_field_keeps_search_optimal(seed):
    rng = np.random.default_rng(100 + seed)
    shape = tuple(int(v) for v in rng.integers(5, 16, size=3))
    blocked = rng.random(shape) < rng.uniform(0.1, 0.4)
    a = tuple(int(rng.integers(0, n)) for n in shape)
    g = tuple(int(rng.integers(0, n)) for n in shape)
    blocked[a] = False
    field = _core.distance_field(blocked, [g])  # the goal itself may be blocked
    router = _core.Router(shape)
    for bend in (0.0, 4.0):
        plain = router.route(blocked, [a], g, bend=bend)
        fast = router.route(blocked, [a], g, bend=bend, dist_to_goal=field[0])
        assert (plain is None) == (fast is None)
        if plain:
            assert fast["cost"] == pytest.approx(plain["cost"], abs=1e-3)
            assert fast["expanded"] <= plain["expanded"]


def test_torch_wavefront_matches_cpp_bfs():
    gpu = pytest.importorskip("pipe_routing.gpu")
    rng = np.random.default_rng(5)
    blocked = rng.random((20, 14, 6)) < 0.3
    goals = [(0, 0, 0), (19, 13, 5), (10, 7, 3)]
    blocked[goals[0]] = True  # a blocked goal is still a goal
    fields, _ = gpu.distance_fields(blocked, goals)
    assert np.array_equal(fields, _core.distance_field(blocked, goals))


@pytest.mark.skipif(not getattr(_core, "has_cuda", False), reason="_core built without CUDA or no GPU")
@pytest.mark.parametrize("method", ["bfs", "wavefront"])
def test_cuda_kernels_match_cpp_bfs(method):
    rng = np.random.default_rng(11)
    for shape in [(20, 14, 6), (33, 1, 7), (64, 48, 16)]:
        blocked = rng.random(shape) < 0.3
        goals = [(0, 0, 0), tuple(s - 1 for s in shape), tuple(s // 2 for s in shape)]
        blocked[goals[0]] = True  # a blocked goal is still a goal
        field, info = _core.distance_field_cuda(blocked, goals, method=method)
        assert np.array_equal(field, _core.distance_field(blocked, goals))
        assert info["steps"] > 0 and info["compute_ms"] >= 0


def test_solve_with_fields_matches_without():
    sc = scene.build(2, radius=1)
    grids = _core.hard_blocked(sc.obstacles, sc.keep_out, sc.nets)
    fields = [_core.distance_field(g, n["outlets"]) for g, n in zip(grids, sc.nets)]
    a = _core.solve(sc.obstacles, sc.keep_out, sc.nets, bend=12.0)
    b = _core.solve(sc.obstacles, sc.keep_out, sc.nets, bend=12.0, fields=fields)
    assert b["violations"]["total"] == 0
    assert b["log"][-1][2] == a["log"][-1][2]
    assert b["expanded"] <= a["expanded"]
