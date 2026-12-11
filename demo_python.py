"""Demo: route two utility networks through a small fab-like scene and compare bend penalties.

Pure-Python reference version (v1). Run:  python demo_python.py  (writes demo_python.png)
"""

from __future__ import annotations

import copy
import time

import numpy as np

from pipe_routing import Network, RouteCost, route_all

# one cell = 0.5 m; the scene is 30 m x 20 m x 5 m
NX, NY, NZ = 60, 40, 10
TOOL_TOPS = [(12, 14, 4), (26, 14, 4), (40, 14, 4), (12, 28, 4), (26, 28, 4), (40, 28, 4)]
OUTLETS_PCW = TOOL_TOPS
OUTLETS_UPW = [(x + 2, y + 2, z) for x, y, z in TOOL_TOPS]


def build_scene() -> tuple[np.ndarray, list[tuple[int, int, int, int, int, int]]]:
    blocked = np.zeros((NX, NY, NZ), dtype=bool)
    boxes = []
    # structural columns every 10 cells, full height
    for x in range(5, NX, 10):
        for y in range(5, NY, 10):
            blocked[x, y, :] = True
            boxes.append((x, y, 0, 1, 1, NZ))
    # process tools on the floor, 4 cells tall
    tools = [(10, 12, 6, 6), (24, 12, 6, 6), (38, 12, 6, 6), (10, 26, 6, 6), (24, 26, 6, 6), (38, 26, 6, 6)]
    for x, y, w, d in tools:
        blocked[x : x + w, y : y + d, 0:4] = True
        boxes.append((x, y, 0, w, d, 4))
    # an existing duct band the pipes must cross over
    blocked[:, 20:22, 6:8] = True
    boxes.append((0, 20, 6, NX, 2, 2))
    # existing cable trays hanging in the ceiling zone
    for x, y, w, d, z in [(14, 6, 2, 12, 8), (30, 4, 2, 14, 7), (18, 24, 14, 2, 8), (44, 26, 2, 12, 8)]:
        blocked[x : x + w, y : y + d, z : z + 1] = True
        boxes.append((x, y, z, w, d, 1))
    # pipes run in the ceiling zone (z >= 7); below it only vertical drops right above each outlet
    keep_out = np.zeros_like(blocked)
    keep_out[:, :, 4:7] = True
    for x, y, z in OUTLETS_PCW + OUTLETS_UPW:
        keep_out[x, y, 4:7] = False
    blocked |= keep_out
    return blocked, boxes


def build_networks() -> list[Network]:
    pcw = Network("PCW (process cooling water)", (0, 2, 8), list(OUTLETS_PCW))
    upw = Network("UPW (ultrapure water)", (0, 37, 8), list(OUTLETS_UPW))
    return [pcw, upw]


def run(bend_penalty: float):
    blocked, boxes = build_scene()
    nets = build_networks()
    t0 = time.perf_counter()
    failed = route_all(blocked, nets, RouteCost(bend_penalty=bend_penalty))
    dt = time.perf_counter() - t0
    return nets, failed, dt, boxes


def main() -> None:
    results = {}
    for penalty in (0.0, 6.0):
        nets, failed, dt, boxes = run(penalty)
        results[penalty] = (nets, boxes)
        print(f"bend_penalty={penalty:g}  time={dt:.2f}s  failed={failed or 'none'}")
        for n in nets:
            print(f"  {n.name:30s} outlets={len(n.outlets)}  length={n.total_length * 0.5:.1f} m  bends={n.total_bends}")
    plot(*results[6.0], "demo_python.png")
    print("wrote demo_python.png")


def plot(nets, boxes, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")
    for x, y, z, w, d, h in boxes:
        ax.bar3d(x, y, z, w, d, h, color="#bbbbbb", alpha=0.25, shade=False, edgecolor="#999999", linewidth=0.2)
    colors = ["#1f6fd1", "#d1471f"]
    for n, c in zip(nets, colors):
        for r in n.routes:
            xs, ys, zs = zip(*[(p[0] + 0.5, p[1] + 0.5, p[2] + 0.5) for p in r.cells])
            ax.plot(xs, ys, zs, color=c, linewidth=2)
        ax.scatter(*[[v + 0.5] for v in n.source], color=c, s=60, marker="s")
        ox, oy, oz = zip(*[(p[0] + 0.5, p[1] + 0.5, p[2] + 0.5) for p in n.outlets])
        ax.scatter(ox, oy, oz, color=c, s=25)
        ax.plot([], [], color=c, label=f"{n.name}: {n.total_length * 0.5:.1f} m, {n.total_bends} bends")
    ax.set_xlim(0, NX)
    ax.set_ylim(0, NY)
    ax.set_zlim(0, NZ)
    ax.set_box_aspect((NX, NY, NZ * 2))
    ax.view_init(elev=35, azim=-60)
    ax.set_xlabel("x (cells, 0.5 m)")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Bend-aware routing of two utility networks (bend penalty 6)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
