"""Demo: two utility networks in a fab-like scene, routed by the C++ core.

Compares routing order (sequential) with negotiated congestion, at 0.25 m cells with 0.25 m clearance.
Run:  python demo.py      (prints a table and writes demo.png)
"""

from __future__ import annotations

from pipe_routing import _core, scene

FITTING_M = 3.0  # one elbow or tee is worth 3 m of pipe


def run(sc, nets, negotiated):
    bend = FITTING_M / sc.cell_m
    return _core.solve(sc.obstacles, sc.keep_out, nets, negotiated=negotiated, bend=bend)


def main() -> None:
    if _core is None:
        raise SystemExit("C++ core not built: see README (cmake or pip install .)")
    print(f"{'scale':>5s} {'method':24s} {'PCW':>22s} {'UPW':>22s} {'cost (m)':>9s} {'iters':>5s} {'time s':>7s} {'viol':>4s}")
    keep = None
    for s in (2, 3):
        sc = scene.build(s, radius=1)
        pcw, upw = sc.nets
        rows = [
            ("sequential, PCW first", [pcw, upw], False),
            ("sequential, UPW first", [upw, pcw], False),
            ("negotiated, PCW first", [pcw, upw], True),
            ("negotiated, UPW first", [upw, pcw], True),
        ]
        for label, nets, neg in rows:
            r = run(sc, nets, neg)
            by_name = {n["name"]: n for n in r["nets"]}

            def fmt(n):
                if not n["routed"]:
                    return "failed"
                return f"{n['length'] * sc.cell_m:5.1f} m {n['elbows']:2d} elb {n['tees']} tee"

            cost_m = r["log"][-1][2] * sc.cell_m
            iters = sum(1 for it, *_ in r["log"] if it >= 0)
            print(f"{s:5d} {label:24s} {fmt(by_name['PCW']):>22s} {fmt(by_name['UPW']):>22s} {cost_m:9.1f} "
                  f"{iters:5d} {r['seconds']:7.3f} {r['violations']['total']:4d}")
            if s == 2 and label == "negotiated, PCW first":
                keep = (sc, r)
    plot(*keep, "demo.png")
    print("wrote demo.png")


def plot(sc, result, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    s = sc.scale
    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")
    for x, y, z, w, d, h in sc.boxes:
        ax.bar3d(x, y, z, w, d, h, color="#bbbbbb", alpha=0.22, shade=False, edgecolor="#999999", linewidth=0.2)
    colors = {"PCW": "#1f6fd1", "UPW": "#d1471f"}
    for net, spec in zip(result["nets"], sc.nets):
        c = colors[net["name"]]
        segs = [[[(v + 0.5) / s for v in a], [(v + 0.5) / s for v in b]] for a, b in net["edges"]]
        ax.add_collection3d(Line3DCollection(segs, colors=c, linewidths=2))
        ax.scatter(*[[(v + 0.5) / s] for v in spec["source"]], color=c, s=60, marker="s")
        ox, oy, oz = zip(*[[(v + 0.5) / s for v in o] for o in spec["outlets"]])
        ax.scatter(ox, oy, oz, color=c, s=25)
        ax.plot([], [], color=c, label=f"{net['name']}: {net['length'] * sc.cell_m:.1f} m, "
                                       f"{net['elbows']} elbows, {net['tees']} tees")
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 40)
    ax.set_zlim(0, 10)
    ax.set_box_aspect((60, 40, 20))
    ax.view_init(elev=35, azim=-60)
    ax.set_xlabel("x (0.5 m)")
    ax.set_ylabel("y (0.5 m)")
    ax.set_zlabel("z (0.5 m)")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(f"Negotiated routing, {sc.cell_m:.2f} m cells, {sc.cell_m:.2f} m clearance (C++ core)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
