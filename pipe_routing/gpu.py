"""Obstacle-aware distance fields on the GPU (PyTorch), used as the A* heuristic.

A* itself is sequential: each expansion depends on the previous one. What parallelises well is the heuristic.
For every outlet we need a lower bound on the remaining length from any cell; Manhattan distance ignores
obstacles, so in a cluttered plant it badly underestimates and A* explores large dead regions.

Here every outlet's exact grid distance (6-neighbour BFS through free cells, ignoring elbows) is computed at
once, as a batched wavefront:   d <- min(d, min over the 6 neighbours of d + 1)   on free cells.
Each step is one data-parallel pass over a [batch, x, y, z] tensor, which is what a GPU is good at; it takes
as many steps as the longest distance. The fields go to the C++ A* (`dist_to_goal` / `fields`), which adds
its elbow lower bound on top, so the search stays optimal and only explores fewer states.

Cells that cannot reach an outlet come out as +inf, and the C++ search prunes them outright.

This is the PyTorch version. `_core.distance_field_cuda` (cpp/src/field_cuda.cu) computes the same fields with
hand-written CUDA kernels, including a frontier BFS that does O(cells) work instead of O(cells x distance);
bench.py compares all of them.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def pick_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def distance_fields(
    blocked: np.ndarray,
    goals: list[tuple[int, int, int]],
    device: str | None = None,
    check_every: int = 16,
) -> tuple[np.ndarray, int]:
    """Steps from every cell to each goal through free cells.

    blocked: bool [nx, ny, nz]. A goal may sit in a blocked cell (the router may always enter its goal).
    Returns (float32 [len(goals), nx, ny, nz], number of wavefront steps run).
    A blocked cell gets 1 + its best free neighbour, so a search that starts there still has a bound.
    """
    dev = pick_device(device)
    free = torch.from_numpy(~np.asarray(blocked, dtype=bool)).to(dev)
    b = len(goals)
    inf = torch.tensor(float("inf"), device=dev)
    d = torch.full((b, *blocked.shape), float("inf"), dtype=torch.float32, device=dev)
    seed = torch.zeros((b, *blocked.shape), dtype=torch.bool, device=dev)
    for i, (x, y, z) in enumerate(goals):
        d[i, x, y, z] = 0.0
        seed[i, x, y, z] = True
    passable = free.unsqueeze(0) | seed  # goals propagate even if blocked

    def neighbour_min(t: torch.Tensor) -> torch.Tensor:
        p = F.pad(t, (1, 1, 1, 1, 1, 1), value=float("inf"))
        return torch.minimum(
            torch.minimum(torch.minimum(p[:, 2:, 1:-1, 1:-1], p[:, :-2, 1:-1, 1:-1]),
                          torch.minimum(p[:, 1:-1, 2:, 1:-1], p[:, 1:-1, :-2, 1:-1])),
            torch.minimum(p[:, 1:-1, 1:-1, 2:], p[:, 1:-1, 1:-1, :-2]),
        )

    steps = 0
    max_steps = int(free.sum().item()) + 1
    while steps < max_steps:
        before = d.clone()
        for _ in range(check_every):  # check for convergence only now and then: each check syncs the GPU
            d = torch.where(passable, torch.minimum(d, neighbour_min(d) + 1.0), d)
        steps += check_every
        if torch.equal(d, before):
            break
    # bound for blocked cells (search starts or the goal's surroundings), never used to propagate
    d = torch.where(passable, d, neighbour_min(d) + 1.0)
    d = torch.where(torch.isnan(d), inf, d)
    return d.cpu().numpy(), steps


def fields_for_networks(obstacles, keep_out, nets, device: str | None = None):
    """Distance fields for every outlet of every network, on each network's own routing grid.

    Returns (list of float32 [n_outlets, nx, ny, nz], seconds). The grids come from the C++ core so the
    fields match exactly what the router sees.
    """
    import time

    from . import _core

    grids = _core.hard_blocked(obstacles, keep_out, nets)
    t0 = time.perf_counter()
    out = [distance_fields(g, list(n["outlets"]), device)[0] for g, n in zip(grids, nets)]
    if pick_device(device).type == "cuda":
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0
