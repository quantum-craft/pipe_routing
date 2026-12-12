"""The demo fab scenes, buildable at any resolution.

`build`: 30 m x 20 m x 5 m, 6 tools, 2 networks of 6 outlets.
`build_large`: 70 m x 45 m x 7 m, 30 tools, about 5x the obstacles, 10 networks of 20 outlets each.

Scale 1 is 0.5 m per cell; scale s divides the cell size by s.
Physical objects go in `obstacles` (they get clearance); zoning rules go in `keep_out` (they do not).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TOOLS = [(10, 12, 6, 6), (24, 12, 6, 6), (38, 12, 6, 6), (10, 26, 6, 6), (24, 26, 6, 6), (38, 26, 6, 6)]
TRAYS = [(14, 6, 2, 12, 8), (30, 4, 2, 14, 7), (18, 24, 14, 2, 8), (44, 26, 2, 12, 8)]
TOOL_TOPS = [(x + 2, y + 2) for x, y, _, _ in TOOLS]


@dataclass
class Scene:
    scale: int
    obstacles: np.ndarray  # bool [x, y, z]
    keep_out: np.ndarray   # bool [x, y, z]
    boxes: list[tuple[float, float, float, float, float, float]]  # in scale-1 cells, for drawing
    nets: list[dict]       # {name, source, outlets, radius}

    @property
    def cell_m(self) -> float:
        return 0.5 / self.scale


def build(scale: int = 1, radius: int = 0) -> Scene:
    s = scale
    nx, ny, nz = 60 * s, 40 * s, 10 * s
    obs = np.zeros((nx, ny, nz), dtype=bool)
    boxes = []

    def box(x, y, z, w, d, h):
        obs[x * s : (x + w) * s, y * s : (y + d) * s, z * s : (z + h) * s] = True
        boxes.append((x, y, z, w, d, h))

    for x in range(5, 60, 10):  # structural columns every 5 m
        for y in range(5, 40, 10):
            box(x, y, 0, 1, 1, 10)
    for x, y, w, d in TOOLS:  # process tools, 2 m tall
        box(x, y, 0, w, d, 4)
    box(0, 20, 6, 60, 2, 2)  # a duct band to cross over
    for x, y, w, d, z in TRAYS:  # cable trays in the ceiling zone
        box(x, y, z, w, d, 1)

    pcw = [(x * s, y * s, 4 * s) for x, y in TOOL_TOPS]
    upw = [((x + 2) * s, (y + 2) * s, 4 * s) for x, y in TOOL_TOPS]
    # zoning: pipes run in the ceiling zone (z >= 3.5 m); below it only straight drops above an outlet
    keep = np.zeros_like(obs)
    keep[:, :, 4 * s : 7 * s] = True
    for x, y, _ in pcw + upw:
        keep[x, y, 4 * s : 7 * s] = False
    nets = [
        {"name": "PCW", "source": (0, 2 * s, 8 * s), "outlets": pcw, "radius": radius},
        {"name": "UPW", "source": (0, 37 * s, 8 * s), "outlets": upw, "radius": radius},
    ]
    return Scene(s, obs, keep, boxes, nets)


# ---- the large hall -------------------------------------------------------------------------------------

LARGE = (140, 90, 14)                 # scale-1 cells of 0.5 m: 70 m x 45 m x 7 m
LARGE_TOOL_XB = [1, 3, 5, 7, 9, 11]   # column bays holding a tool (bay i spans cells 10i+6 .. 10i+14)
LARGE_TOOL_YB = [0, 2, 3, 5, 7]
LARGE_TOOL_H = 5                      # tools 2.5 m tall, outlets on top
LARGE_DROP_TOP = 8                    # below 4 m pipes only drop straight down to an outlet
LARGE_NETS = ["PCW", "UPW", "CDA", "GN2", "PN2", "PV", "HV", "Ar", "He", "CHW"]
LARGE_PER_NET = 20


def build_large(scale: int = 1, radius: int = 0, seed: int = 3) -> Scene:
    """30 tools, 126 columns, 5 duct bands, 20 cable trays; 10 networks, each feeding 20 of the 30 tools."""
    s = scale
    nx, ny, nz = LARGE
    obs = np.zeros((nx * s, ny * s, nz * s), dtype=bool)
    boxes = []

    def box(x, y, z, w, d, h):
        obs[x * s : (x + w) * s, y * s : (y + d) * s, z * s : (z + h) * s] = True
        boxes.append((x, y, z, w, d, h))

    for x in range(5, nx, 10):  # structural columns every 5 m
        for y in range(5, ny, 10):
            box(x, y, 0, 1, 1, nz)
    tools = []
    for j in LARGE_TOOL_YB:  # process tools, 4.5 m square
        for i in LARGE_TOOL_XB:
            x, y = 10 * i + 6, 10 * j + 6
            box(x, y, 0, 9, 9, LARGE_TOOL_H)
            tools.append((x, y))
    for y in (20, 50, 80):  # duct bands, 1 m x 1 m, to cross over or under
        box(0, y, 9, nx, 2, 2)
    for x in (40, 100):
        box(x, 0, 11, 2, ny, 2)
    rng = np.random.default_rng(seed)
    for _ in range(20):  # cable trays at 5-6.5 m
        along_x = rng.random() < 0.5
        n = int(rng.integers(12, 30))
        x = int(rng.integers(2, nx - (n if along_x else 3) - 2))
        y = int(rng.integers(2, ny - (3 if along_x else n) - 2))
        z = int(rng.integers(10, 13))
        box(x, y, z, *((n, 2) if along_x else (2, n)), 1)

    nets, outlets_all = [], []
    for k, name in enumerate(LARGE_NETS):
        sx, sy = k % 4, k // 4  # each network has its own spot on a tool's top (4 x 3 slots)
        served = [t for t in range(len(tools)) if (t + k) % 3 != 0][:LARGE_PER_NET]
        outs = [((tools[t][0] + 1 + 2 * sx) * s, (tools[t][1] + 1 + 3 * sy) * s, LARGE_TOOL_H * s) for t in served]
        outlets_all += outs
        src = (0 if k % 2 == 0 else nx * s - 1, (4 + 9 * k) * s, (nz - 2) * s)  # on the side walls
        nets.append({"name": name, "source": src, "outlets": outs, "radius": radius})
    keep = np.zeros_like(obs)
    keep[:, :, LARGE_TOOL_H * s : LARGE_DROP_TOP * s] = True
    for x, y, _ in outlets_all:
        keep[x, y, LARGE_TOOL_H * s : LARGE_DROP_TOP * s] = False
    return Scene(s, obs, keep, boxes, nets)
