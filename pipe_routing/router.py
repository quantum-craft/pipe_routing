"""Bend-aware 3D pipe routing on a voxel grid.

Single connection: A* over states (cell, incoming direction[, bends used]).
Cost = length * step_cost + bends * bend_penalty, so the search can trade a
longer run for fewer elbows. An optional max_bends turns the elbow count into
a hard constraint.

Several outlets: a greedy Steiner-tree heuristic. Start from the source, then
repeatedly connect the outlet that is cheapest to reach from the tree built so
far, searching from every tree cell at once (a branch may leave the tree in any
direction: that is a tee).

Several networks (for example cooling water and ultrapure water): routed one
after another; cells used by a finished network become obstacles for the next.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

import numpy as np

Cell = tuple[int, int, int]

# six axis directions: +x, -x, +y, -y, +z, -z
DIRS: tuple[Cell, ...] = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
NO_DIR = -1


def _opposite(d: int) -> int:
    return d ^ 1  # 0<->1, 2<->3, 4<->5


@dataclass
class RouteCost:
    step_cost: float = 1.0
    bend_penalty: float = 4.0
    max_bends: int | None = None  # hard limit per connection; None = no limit


@dataclass
class Route:
    cells: list[Cell]
    length: int  # number of unit segments
    bends: int
    cost: float


@dataclass
class Network:
    name: str
    source: Cell
    outlets: list[Cell]
    cells: set[Cell] = field(default_factory=set)
    routes: list[Route] = field(default_factory=list)

    @property
    def total_length(self) -> int:
        return sum(r.length for r in self.routes)

    @property
    def total_bends(self) -> int:
        return sum(r.bends for r in self.routes)


def _bend_lower_bound(cell: Cell, d: int, goal: Cell) -> int:
    """Fewest elbows still needed to reach goal from cell heading in direction d."""
    delta = [g - c for g, c in zip(goal, cell)]
    k = sum(1 for v in delta if v != 0)
    if k == 0:
        return 0
    if d == NO_DIR:
        return k - 1
    axis, sign = d // 2, (1 if d % 2 == 0 else -1)
    if delta[axis] != 0 and (delta[axis] > 0) == (sign > 0):
        return k - 1
    return k


def route(
    blocked: np.ndarray,
    starts: list[tuple[Cell, int]],
    goal: Cell,
    cost: RouteCost,
) -> Route | None:
    """A* from any of `starts` (cell, incoming direction) to `goal`.

    `blocked` is a boolean voxel grid; True cells cannot be entered.
    Returns None when no route satisfies the constraints.
    """
    shape = blocked.shape
    limit = cost.max_bends
    counter = itertools.count()

    def h(cell: Cell, d: int) -> float:
        manhattan = sum(abs(g - c) for g, c in zip(goal, cell))
        return manhattan * cost.step_cost + _bend_lower_bound(cell, d, goal) * cost.bend_penalty

    # state = (cell, dir, bends); bends is tracked only when a limit is set
    open_heap: list = []
    best: dict = {}
    parent: dict = {}
    for cell, d in starts:
        state = (cell, d, 0)
        best[state] = 0.0
        parent[state] = None
        heapq.heappush(open_heap, (h(cell, d), next(counter), 0.0, state))

    while open_heap:
        _, _, g, state = heapq.heappop(open_heap)
        if g > best.get(state, float("inf")):
            continue
        cell, d, b = state
        if cell == goal:
            return _rebuild(parent, state, g)
        for nd, (dx, dy, dz) in enumerate(DIRS):
            if d != NO_DIR and nd == _opposite(d):
                continue  # no U-turn inside a cell
            nxt = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
            if not (0 <= nxt[0] < shape[0] and 0 <= nxt[1] < shape[1] and 0 <= nxt[2] < shape[2]):
                continue
            if blocked[nxt] and nxt != goal:
                continue
            turn = d != NO_DIR and nd != d
            nb = b + 1 if turn else b
            if limit is not None and nb > limit:
                continue
            ng = g + cost.step_cost + (cost.bend_penalty if turn else 0.0)
            nstate = (nxt, nd, nb if limit is not None else 0)
            if ng < best.get(nstate, float("inf")):
                best[nstate] = ng
                parent[nstate] = state
                heapq.heappush(open_heap, (ng + h(nxt, nd), next(counter), ng, nstate))
    return None


def _rebuild(parent: dict, state, g: float) -> Route:
    cells: list[Cell] = []
    dirs: list[int] = []
    s = state
    while s is not None:
        cells.append(s[0])
        dirs.append(s[1])
        s = parent[s]
    cells.reverse()
    dirs.reverse()
    moves = dirs[1:]  # direction of each segment
    bends = sum(1 for a, b in zip(moves, moves[1:]) if a != b)
    # a branch that leaves the tree is a tee, not an elbow, so the first move adds no bend
    return Route(cells=cells, length=len(cells) - 1, bends=bends, cost=g)


def route_network(blocked: np.ndarray, net: Network, cost: RouteCost) -> bool:
    """Connect net.source to every outlet with a greedy Steiner tree. Returns False if any outlet fails."""
    if blocked[net.source]:
        raise ValueError(f"{net.name}: source {net.source} is inside an obstacle")
    net.cells = {net.source}
    remaining = list(net.outlets)
    while remaining:
        # cheapest outlet first, by Manhattan distance to the tree (cheap proxy)
        remaining.sort(key=lambda o: min(sum(abs(a - b) for a, b in zip(o, c)) for c in net.cells))
        outlet = remaining.pop(0)
        outlets = set(net.outlets)
        # tee off anywhere on the tree except at an outlet, which is a pipe end
        starts = [(c, NO_DIR) for c in net.cells if c not in outlets]
        r = route(blocked, starts, outlet, cost)
        if r is None:
            return False
        net.routes.append(r)
        net.cells.update(r.cells)
    return True


def route_all(blocked: np.ndarray, networks: list[Network], cost: RouteCost) -> list[str]:
    """Route networks in order; each finished network blocks the next. Returns names that failed."""
    grid = blocked.copy()
    failed = []
    for net in networks:
        # other networks' endpoints are reserved too
        others = {p for n in networks if n is not net for p in [n.source, *n.outlets]}
        scratch = grid.copy()
        for p in others:
            scratch[p] = True
        if not route_network(scratch, net, cost):
            failed.append(net.name)
            continue
        for c in net.cells:
            grid[c] = True
    return failed
