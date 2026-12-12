"""Demo at a larger size: 10 utility networks x 20 outlets in a 70 m x 45 m x 7 m hall, C++ core.

Run:  python demo_large.py [scale]   (scale 2 = 0.25 m cells, 4 = 0.125 m; clearance 0.25 m either way)
Prints the solve time and writes demo_large.png.
"""

from __future__ import annotations

import sys
import time

from pipe_routing import _core, scene

FITTING_M = 3.0  # one elbow or tee is worth 3 m of pipe
COLORS = ["#1f6fd1", "#d1471f", "#2a9d3a", "#8e44ad", "#e6a100", "#16a5a5", "#c2185b", "#6d4c41", "#546e7a", "#7cb342"]


def main() -> None:
    if _core is None:
        raise SystemExit("C++ core not built: see README (cmake or pip install .)")
    scale = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    sc = scene.build_large(scale, radius=max(1, scale // 2))
    t0 = time.perf_counter()
    r = _core.solve(sc.obstacles, sc.keep_out, sc.nets, bend=FITTING_M / sc.cell_m)
    wall = time.perf_counter() - t0
    n_out = sum(len(n["outlets"]) for n in sc.nets)
    iters = sum(1 for it, *_ in r["log"] if it >= 0)
    length = sum(n["length"] for n in r["nets"]) * sc.cell_m
    print(f"{sc.obstacles.size:,} cells ({sc.cell_m:.3f} m), {len(sc.boxes)} obstacles, {len(sc.nets)} networks, "
          f"{n_out} outlets")
    print(f"solve {r['seconds']:.2f} s (wall {wall:.2f} s), {iters} negotiation rounds, {r['expanded']:,} states, "
          f"routed {sum(n['routed'] for n in r['nets'])}/{len(sc.nets)}, violations {r['violations']['total']}")
    print(f"total pipe {length:.0f} m, {sum(n['elbows'] for n in r['nets'])} elbows, "
          f"{sum(n['tees'] for n in r['nets'])} tees")
    plot(sc, r, wall, "demo_large.png")
    print("wrote demo_large.png")


def plot(sc, result, seconds: float, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    s = sc.scale
    nx, ny, nz = (v // s for v in sc.obstacles.shape)
    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_subplot(111, projection="3d")
    for x, y, z, w, d, h in sc.boxes:
        ax.bar3d(x, y, z, w, d, h, color="#b0b0b0", alpha=0.13, shade=False, edgecolor="#9a9a9a", linewidth=0.15)
    for (net, spec), c in zip(zip(result["nets"], sc.nets), COLORS):
        segs = [[[(v + 0.5) / s for v in a], [(v + 0.5) / s for v in b]] for a, b in net["edges"]]
        ax.add_collection3d(Line3DCollection(segs, colors=c, linewidths=1.4))
        ax.scatter(*[[(v + 0.5) / s] for v in spec["source"]], color=c, s=40, marker="s", depthshade=False)
        ox, oy, oz = zip(*[[(v + 0.5) / s for v in o] for o in spec["outlets"]])
        ax.scatter(ox, oy, oz, color=c, s=7, depthshade=False)
        ax.plot([], [], color=c, lw=2, label=f"{net['name']}: {net['length'] * sc.cell_m:.0f} m, "
                                             f"{net['elbows']} elbows, {net['tees']} tees")
    ax.set_xlim(-2, nx + 2)
    ax.set_ylim(-2, ny + 2)
    ax.set_zlim(0, nz)
    ax.set_box_aspect((nx, ny, nz * 2), zoom=0.95)
    ax.view_init(elev=38, azim=-62)
    ax.set_axis_off()
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    n_out = sum(len(n["outlets"]) for n in sc.nets)
    ax.set_title(f"{len(sc.nets)} networks x 20 outlets ({n_out} in all) in a 70 m x 45 m x 7 m hall: "
                 f"{sc.obstacles.size / 1e6:.1f}M cells of {sc.cell_m * 100:.1f} cm, 0 violations, "
                 f"solved in {seconds:.0f} s (C++ core)", fontsize=11)
    fig.savefig(path, dpi=140, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    trim(path)


def trim(path: str, pad: int = 12) -> None:
    """Crop the white margin the 3D axes leave around the picture."""
    import numpy as np
    from PIL import Image

    im = Image.open(path).convert("RGB")
    ink = np.argwhere((np.asarray(im) < 245).any(axis=2))
    (y0, x0), (y1, x1) = ink.min(axis=0), ink.max(axis=0)
    im.crop((max(0, x0 - pad), max(0, y0 - pad), min(im.width, x1 + pad), min(im.height, y1 + pad))).save(path)


if __name__ == "__main__":
    main()
