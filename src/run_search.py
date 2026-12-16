"""Part C - Problem solving by search: experiments + figures."""
import json
import os
import random
import statistics as st

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from plot_style import PALETTE, ALGO_COLORS, draw_grid
from grid_world import GridWorld, SHOWCASE_MAP, MULTI_MAP, TINY_MAP, random_city
from search import (DeliveryProblem, MultiDeliveryProblem, graph_search, astar_trace,
                    h_zero, h_manhattan, h_euclid, make_weighted, h_multi_max, h_multi_mst)

FIG = os.environ.get("FIG_DIR", "../figures")
RES = os.environ.get("RES_DIR", "../results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)


def mark(ax, pos, text, color, r=0.42):
    ax.add_patch(plt.Circle((pos[1], pos[0]), r, color=color, zorder=5))
    ax.text(pos[1], pos[0], text, ha="center", va="center", color="white",
            fontsize=8, fontweight="bold", zorder=6)


def legend_cells(ax, loc="upper center", extra=()):
    h = [Patch(color="#2F3E46", label="building (blocked)"),
         Patch(facecolor="#FFFFFF", edgecolor="#999", label="road (cost 1)"),
         Patch(color="#F6C28B", label="congested (cost 4)")] + list(extra)
    ax.legend(handles=h, loc=loc, bbox_to_anchor=(0.5, -0.02), ncol=3 + len(extra), fontsize=8)


def main():
    out = {}
    world = GridWorld(SHOWCASE_MAP)
    goal = world.packages[0]
    prob = DeliveryProblem(world, world.depot, goal)

    # ---------------------------------------------------------- the map
    fig, ax = plt.subplots(figsize=(8, 6))
    draw_grid(ax, world.grid, "The robot's city: 14 x 20 grid (Depot D -> Customer C)")
    mark(ax, world.depot, "D", PALETTE["navy"])
    mark(ax, goal, "C", PALETTE["orange"])
    legend_cells(ax)
    fig.savefig(f"{FIG}/01_city_map.png")
    plt.close(fig)

    # ---------------------------------------------------------- 4 algorithms
    runs = [("BFS", "bfs", None), ("DFS", "dfs", None), ("UCS", "ucs", None),
            ("A*", "astar", h_manhattan), ("Greedy", "greedy", h_manhattan)]
    res = {name: graph_search(prob, s, h) for name, s, h in runs}
    out["single"] = {k: {kk: v[kk] for kk in ("cost", "length", "expanded", "generated",
                                                "max_frontier", "time_ms")} for k, v in res.items()}
    out["single"]["optimal_cost"] = res["UCS"]["cost"]
    out["single"]["actions_astar"] = res["A*"]["actions"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    for ax, name in zip(axes.flat, ["BFS", "DFS", "UCS", "A*"]):
        r = res[name]
        draw_grid(ax, world.grid)
        ex = np.array(r["expansion_order"])
        ax.scatter(ex[:, 1], ex[:, 0], s=55, marker="s", color=ALGO_COLORS[name], alpha=0.35,
                   linewidths=0, zorder=2)
        p = np.array(r["path"])
        ax.plot(p[:, 1], p[:, 0], color=PALETTE["red"], lw=2.6, zorder=4)
        mark(ax, world.depot, "D", PALETTE["navy"])
        mark(ax, goal, "C", PALETTE["orange"])
        ax.set_title(f"{name}: path cost {r['cost']}, {r['length']} moves, "
                     f"{r['expanded']} nodes expanded")
    handles = [Patch(color="#999", alpha=0.4, label="expanded (explored) cells"),
               Line2D([0], [0], color=PALETTE["red"], lw=2.6, label="returned path")]
    fig.legend(handles=handles, loc="lower center", ncol=2)
    fig.suptitle("Same problem, four strategies: what each algorithm explores and returns",
                 fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(f"{FIG}/02_search_paths.png")
    plt.close(fig)

    # ---------------------------------------------------------- bars (showcase)
    names = ["BFS", "DFS", "UCS", "A*", "Greedy"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, key, lab in zip(axes, ["cost", "expanded", "max_frontier"],
                            ["Path cost (lower = better route)", "Nodes expanded (time)",
                             "Max frontier size (memory)"]):
        vals = [res[n][key] for n in names]
        bars = ax.bar(names, vals, color=[ALGO_COLORS[n] for n in names])
        ax.bar_label(bars, fontsize=9)
        ax.set_title(lab)
        ax.grid(axis="x", visible=False)
    axes[0].axhline(res["UCS"]["cost"], ls="--", color=PALETTE["red"], lw=1)
    fig.tight_layout()
    fig.savefig(f"{FIG}/03_search_bars.png")
    plt.close(fig)

    # ---------------------------------------------------------- A* trace (first steps)
    trace = astar_trace(prob, h_manhattan, max_steps=6)
    out["astar_trace"] = [dict(expanded=list(s["expanded"]), g=s["g"], h=s["h"], f=s["f"],
                               children=[(a, list(p), g, h, f) for a, p, g, h, f in s["children"]])
                          for s in trace]

    # ---------------------------------------------------------- heuristic study
    hs = [("UCS (h=0)", "astar", h_zero), ("A* Euclidean", "astar", h_euclid),
          ("A* Manhattan", "astar", h_manhattan), ("A* 2xManhattan", "astar", make_weighted(h_manhattan, 2)),
          ("A* 3xManhattan", "astar", make_weighted(h_manhattan, 3)), ("Greedy", "greedy", h_manhattan)]
    rng = random.Random(7)
    worlds = [random_city(H=30, W=30, wall_density=0.22, n_congested_blobs=14, seed=1000 + k)
              for k in range(60)]
    bench = {n: {"expanded": [], "ratio": [], "time": []} for n, _, _ in hs}
    bench_alg = {n: {"expanded": [], "ratio": [], "time": []} for n in names}
    for w in worlds:
        p = DeliveryProblem(w, w.depot, w.packages[0])
        opt = graph_search(p, "ucs", record=False)["cost"]
        for n, s, h in hs:
            r = graph_search(p, s, h, record=False)
            bench[n]["expanded"].append(r["expanded"])
            bench[n]["ratio"].append(r["cost"] / opt)
            bench[n]["time"].append(r["time_ms"])
        for n, s, h in runs:
            r = graph_search(p, s, h, record=False)
            bench_alg[n]["expanded"].append(r["expanded"])
            bench_alg[n]["ratio"].append(r["cost"] / opt)
            bench_alg[n]["time"].append(r["time_ms"])
    summ = lambda B: {n: dict(expanded=st.mean(v["expanded"]), ratio=st.mean(v["ratio"]),
                              optimal_pct=100 * np.mean(np.isclose(v["ratio"], 1.0)),
                              time_ms=st.mean(v["time"])) for n, v in B.items()}
    out["benchmark_algorithms"] = summ(bench_alg)
    out["benchmark_heuristics"] = summ(bench)
    out["benchmark_maps"] = len(worlds)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    S = out["benchmark_algorithms"]
    ax = axes[0]
    bars = ax.bar(names, [S[n]["expanded"] for n in names], color=[ALGO_COLORS[n] for n in names])
    ax.bar_label(bars, fmt="%.0f", fontsize=9)
    ax.set_title(f"Average nodes expanded ({len(worlds)} random 30x30 cities)")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    bars = ax.bar(names, [S[n]["ratio"] for n in names], color=[ALGO_COLORS[n] for n in names])
    ax.bar_label(bars, fmt="%.2f", fontsize=9)
    ax.axhline(1, ls="--", color=PALETTE["red"], lw=1)
    ax.set_ylim(0.9, max(S[n]["ratio"] for n in names) * 1.1)
    ax.set_title("Average path cost / optimal cost  (1.00 = optimal)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/04_search_benchmark.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    H = out["benchmark_heuristics"]
    cols = [PALETTE["gold"], PALETTE["sky"], PALETTE["teal"], PALETTE["purple"], PALETTE["navy"], PALETTE["orange"]]
    for (n, _, _), c in zip(hs, cols):
        ax.scatter(H[n]["expanded"], H[n]["ratio"], s=140, color=c, zorder=3)
        ax.annotate(n, (H[n]["expanded"], H[n]["ratio"]), textcoords="offset points",
                    xytext=(6, -16) if n == "A* Euclidean" else (8, 6), fontsize=9)
    ax.axhline(1, ls="--", color=PALETTE["red"], lw=1)
    ax.set_xlabel("average nodes expanded (search effort)")
    ax.set_ylabel("average cost / optimal")
    ax.set_title("Heuristic trade-off: admissible = optimal; inflated = faster but worse")
    fig.tight_layout()
    fig.savefig(f"{FIG}/05_heuristics.png")
    plt.close(fig)

    # ---------------------------------------------------------- multi delivery
    mw = GridWorld(MULTI_MAP)
    multi = {}
    for ret in (False, True):
        mp = MultiDeliveryProblem(mw, mw.depot, mw.packages, return_to_depot=ret)
        for n, s, h in [("UCS", "ucs", None), ("A* (max dist)", "astar", h_multi_max),
                        ("A* (MST)", "astar", h_multi_mst)]:
            r = graph_search(mp, s, h, record=False)
            multi[f"{n}|{'return' if ret else 'no return'}"] = dict(
                cost=r["cost"], length=r["length"], expanded=r["expanded"], time_ms=r["time_ms"])
            if ret and n == "A* (MST)":
                best = r
    out["multi"] = multi
    out["multi_packages"] = [list(p) for p in mw.packages]
    out["multi_state_space_size"] = len(mw.free_cells()) * 2 ** len(mw.packages)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    draw_grid(ax, mw.grid, f"Optimal tour (A* + MST heuristic): cost {best['cost']}, {best['length']} moves")
    p = np.array([(s[0], s[1]) for s in best["path"]])
    ax.plot(p[:, 1], p[:, 0], color=PALETTE["red"], lw=2.4, zorder=4)
    order, seen = [], set()
    for s in best["path"]:
        if (s[0], s[1]) in mw.packages and (s[0], s[1]) not in seen:
            seen.add((s[0], s[1]))
            order.append((s[0], s[1]))
    mark(ax, mw.depot, "D", PALETTE["navy"])
    for k, pk in enumerate(order, 1):
        mark(ax, pk, str(k), PALETTE["orange"])
    out["multi_order"] = [list(x) for x in order]
    ax = axes[1]
    labels = ["UCS", "A* (max dist)", "A* (MST)"]
    x = np.arange(3)
    v1 = [multi[f"{l}|no return"]["expanded"] for l in labels]
    v2 = [multi[f"{l}|return"]["expanded"] for l in labels]
    b1 = ax.bar(x - 0.2, v1, 0.4, label="deliver 3 parcels", color=PALETTE["sky"])
    b2 = ax.bar(x + 0.2, v2, 0.4, label="deliver 3 + return to depot", color=PALETTE["teal"])
    ax.bar_label(b1, fontsize=8)
    ax.bar_label(b2, fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_title("States expanded (all three find the same optimal cost)")
    ax.legend()
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/06_multi_delivery.png")
    plt.close(fig)

    # ---------------------------------------------------------- tiny hand-traceable example
    tiny = GridWorld(TINY_MAP)
    tp = DeliveryProblem(tiny, tiny.depot, tiny.packages[0])
    tr = astar_trace(tp, h_manhattan, max_steps=20)
    out["tiny_trace"] = [dict(expanded=list(s["expanded"]), g=s["g"], h=s["h"], f=s["f"],
                              children=[(a, list(p), g, h, f) for a, p, g, h, f in s["children"]],
                              frontier=[(f, list(p), g) for f, p, g in s["frontier"]]) for s in tr]
    out["tiny_results"] = {n: dict(cost=r["cost"], expanded=r["expanded"], path=[list(p) for p in r["path"]])
                           for n, r in [(n, graph_search(tp, s, h)) for n, s, h in
                                        [("BFS", "bfs", None), ("UCS", "ucs", None), ("A*", "astar", h_manhattan)]]}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, name in zip(axes, ["BFS", "A*"]):
        draw_grid(ax, tiny.grid)
        r = out["tiny_results"][name]
        p = np.array(r["path"])
        ax.plot(p[:, 1], p[:, 0], color=PALETTE["red"], lw=3, zorder=4)
        for rr in range(tiny.H):
            for cc in range(tiny.W):
                if tiny.grid[rr][cc] != "#":
                    hval = abs(rr - 3) + abs(cc - 3)
                    ax.text(cc + 0.42, rr - 0.36, f"h={hval}", ha="right", va="top", fontsize=7.5, color="#555")
                    ax.text(cc - 0.42, rr + 0.42, f"c={tiny.cost((rr, cc))}", ha="left", va="bottom",
                            fontsize=7.5, color="#555")
        mark(ax, tiny.depot, "D", PALETTE["navy"], r=0.22)
        mark(ax, tiny.packages[0], "C", PALETTE["orange"], r=0.22)
        ax.set_title(f"{name}: cost {r['cost']}, {r['expanded']} nodes expanded")
    fig.suptitle("Tiny 4x4 example used for the hand trace (h = Manhattan distance, c = cost to enter)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG}/24_astar_tiny.png")
    plt.close(fig)

    json.dump(out, open(f"{RES}/search_results.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    o = main()
    for k, v in o["single"].items():
        print(k, v)
    print(json.dumps(o["benchmark_algorithms"], indent=1))
    print(json.dumps(o["benchmark_heuristics"], indent=1))
    print(json.dumps(o["multi"], indent=1), o["multi_order"])
