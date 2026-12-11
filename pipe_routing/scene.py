"""The demo fab scene, buildable at any resolution.

Scale 1 is 0.5 m per cell (60 x 40 x 10 cells for 30 m x 20 m x 5 m); scale s divides the cell size by s.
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
