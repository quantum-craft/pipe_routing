import numpy as np

from pipe_routing import Network, RouteCost, route, route_all


def empty(n=10):
    return np.zeros((n, n, n), dtype=bool)


def test_straight_line_has_no_bends():
    r = route(empty(), [((0, 0, 0), -1)], (5, 0, 0), RouteCost())
    assert r.length == 5 and r.bends == 0


def test_two_axes_need_exactly_one_bend():
    r = route(empty(), [((0, 0, 0), -1)], (4, 3, 0), RouteCost(bend_penalty=4))
    assert r.length == 7 and r.bends == 1


def test_three_axes_need_two_bends():
    r = route(empty(), [((0, 0, 0), -1)], (3, 3, 3), RouteCost(bend_penalty=4))
    assert r.length == 9 and r.bends == 2


def test_wall_forces_detour():
    g = empty()
    g[3, :, :5] = True  # wall at x=3 below z=5
    r = route(g, [((0, 0, 0), -1)], (6, 0, 0), RouteCost())
    assert r is not None
    assert all(not g[c] for c in r.cells)
    assert r.length > 6


def test_bend_penalty_trades_length_for_fewer_elbows():
    # a block with a cross-shaped corridor: zig-zagging through it is not shorter,
    # so a high bend penalty must pick a route with the fewest elbows
    g = np.zeros((12, 12, 1), dtype=bool)
    g[2:10, 2:10, 0] = True
    g[2:10, 5, 0] = False
    g[5, 2:10, 0] = False
    start, goal = [((0, 0, 0), -1)], (11, 11, 0)
    loose = route(g, start, goal, RouteCost(bend_penalty=0))
    strict = route(g, start, goal, RouteCost(bend_penalty=100))
    assert strict.length == loose.length == 22  # Manhattan distance, both optimal in length
    assert strict.bends == 1
    assert strict.bends <= loose.bends


def test_max_bends_is_a_hard_limit():
    g = np.zeros((7, 7, 1), dtype=bool)
    g[0:6, 3, 0] = True  # wall with a gap only at x=6
    goal = (0, 6, 0)
    assert route(g, [((0, 0, 0), -1)], goal, RouteCost(max_bends=1)) is None
    r = route(g, [((0, 0, 0), -1)], goal, RouteCost(max_bends=2))
    assert r is not None and r.bends == 2


def test_network_connects_every_outlet_as_one_tree():
    net = Network("PCW", (0, 0, 0), [(8, 0, 0), (8, 8, 0), (0, 8, 0)])
    assert route_all(empty(), [net], RouteCost()) == []
    for o in net.outlets:
        assert o in net.cells
    # a tree that shares trunk is shorter than three separate runs from the source
    separate = 8 + 16 + 8
    assert net.total_length < separate


def test_networks_do_not_share_cells():
    a = Network("PCW", (0, 4, 0), [(9, 4, 0)])
    b = Network("UPW", (4, 0, 0), [(4, 9, 0)])
    g = np.zeros((10, 10, 3), dtype=bool)
    assert route_all(g, [a, b], RouteCost()) == []
    assert not (a.cells & b.cells)
