"""Part D - Adversarial search (Minimax, Alpha-Beta) and Expectimax: experiments + figures."""
import json
import os
import statistics as st
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_style import PALETTE, draw_grid
from adversarial import (ROUTE_TREE, EVENT_PROBS, tree_minimax, tree_expectimax, tree_alphabeta_trace,
                         DeliveryGame, choose, play, fmt)

FIG = os.environ.get("FIG_DIR", "../figures")
RES = os.environ.get("RES_DIR", "../results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)


def draw_route_tree(path):
    best_mm, mm = tree_minimax()
    best_ex, ex = tree_expectimax()
    _, _, _, pruned = tree_alphabeta_trace()
    pruned_set = {(r, e) for r, e, _ in pruned}
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7.0)
    ax.axis("off")
    root = (6.5, 5.4)
    ax.add_patch(plt.Polygon([[6.1, 5.1], [6.9, 5.1], [6.5, 5.75]], color=PALETTE["teal"]))
    ax.text(6.5, 5.95, f"ROBOT (MAX)\nminimax = {mm[best_mm]}   expectimax = {ex[best_ex]:.1f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold")
    xs = [2.2, 6.5, 10.8]
    for (route, kids), x in zip(ROUTE_TREE.items(), xs):
        y = 3.4
        col = PALETTE["red"]
        ax.plot([root[0], x], [5.1, y + 0.3], color="#555", lw=1.2)
        ax.add_patch(plt.Polygon([[x - 0.4, y + 0.35], [x + 0.4, y + 0.35], [x, y - 0.3]], color=col))
        tag = []
        if route == best_mm:
            tag.append("minimax choice")
        if route == best_ex:
            tag.append("expectimax choice")
        ax.text(x, y + 0.55, f"{route}\nMIN value = {mm[route]} | EXP value = {ex[route]:.1f}"
                + ("\n<- " + " & ".join(tag) if tag else ""),
                ha="center", va="bottom", fontsize=9,
                fontweight="bold" if tag else "normal")
        for k, ((ev, leaf), p) in enumerate(zip(kids, EVENT_PROBS)):
            lx = x - 1.4 + 1.4 * k
            is_pruned = (route, ev) in pruned_set
            ax.plot([x, lx], [y - 0.3, 1.55], color="#bbb" if is_pruned else "#555",
                    lw=1.0, ls="--" if is_pruned else "-")
            ax.text((x + lx) / 2 - 0.15, (y - 0.3 + 1.55) / 2, f"p={p}", fontsize=7.5, color=PALETTE["purple"])
            box = dict(boxstyle="round,pad=0.3", fc="#eeeeee" if is_pruned else "white",
                       ec="#bbb" if is_pruned else "#333")
            ax.text(lx, 1.3, str(leaf), ha="center", va="center", fontsize=12,
                    color="#aaa" if is_pruned else "black", bbox=box)
            ax.text(lx, 0.75, ev + ("\n(pruned)" if is_pruned else ""), ha="center", va="top", fontsize=8,
                    color=PALETTE["red"] if is_pruned else "#333")
    ax.set_title("Route choice as a game tree. Alpha-beta never looks at the grey leaves; "
                 "Expectimax (probabilities p) prefers a different route", fontsize=11)
    fig.savefig(path)
    plt.close(fig)


def main(n_random_games=150, depth=6):
    out = {}
    # ------------------------------------------------------------- explicit tree
    best_mm, mm = tree_minimax()
    best_ex, ex = tree_expectimax()
    best_ab, v_ab, trace, pruned = tree_alphabeta_trace()
    out["tree"] = dict(minimax_choice=best_mm, minimax_values=mm, expectimax_choice=best_ex,
                       expectimax_values=ex, alphabeta_choice=best_ab, alphabeta_value=v_ab,
                       pruned=pruned, trace=[[str(t[0]), t[1], fmt(t[2]), fmt(t[3]), str(t[4]), t[5]]
                                             for t in trace], probs=EVENT_PROBS)
    draw_route_tree(f"{FIG}/07_route_game_tree.png")

    # ------------------------------------------------------------- grid game
    g = DeliveryGame()
    s0 = g.initial_state()
    nodes = {"minimax": [], "alphabeta": [], "expectimax": []}
    depths = list(range(1, 9))
    for d in depths:
        for algo in nodes:
            t0 = time.perf_counter()
            a, v, n = choose(g, s0, algo, d)
            nodes[algo].append(dict(depth=d, action=a, value=v, nodes=n,
                                    ms=(time.perf_counter() - t0) * 1000))
    out["nodes_vs_depth"] = nodes

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for algo, c, m in [("minimax", PALETTE["orange"], "o"), ("alphabeta", PALETTE["teal"], "s"),
                       ("expectimax", PALETTE["purple"], "^")]:
        ax.plot(depths, [r["nodes"] for r in nodes[algo]], marker=m, color=c, label=algo, lw=2,
                ls=":" if algo == "expectimax" else "-")
    ax.set_yscale("log")
    ax.set_xlabel("search depth (plies: robot move + opponent move = 2 plies)")
    ax.set_ylabel("nodes visited (log scale)")
    ax.set_title("Alpha-beta returns the same decision with far fewer nodes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG}/08_alphabeta_nodes.png")
    plt.close(fig)

    # simulations: robot algorithm x opponent behaviour
    sims = {}
    trajs = {}
    for robot in ["alphabeta", "expectimax"]:
        for opp in ["adversarial", "random"]:
            n = 1 if opp == "adversarial" else n_random_games
            t0 = time.perf_counter()
            R = [play(g, robot, opp, depth=depth, seed=k, record=(k == 0)) for k in range(n)]
            sims[f"{robot}|{opp}"] = dict(
                games=n, win_rate=float(np.mean([r["win"] for r in R])),
                crash_rate=float(np.mean([r["crash"] for r in R])),
                timeout_rate=float(np.mean([not r["win"] and not r["crash"] for r in R])),
                avg_score=float(st.mean(r["score"] for r in R)),
                avg_turns=float(st.mean(r["turns"] for r in R)),
                avg_nodes_per_game=float(st.mean(r["robot_nodes"] for r in R)),
                seconds=time.perf_counter() - t0)
            trajs[f"{robot}|{opp}"] = R[0]["trajectory"]
    out["simulation"] = sims
    out["simulation_depth"] = depth

    # trajectories figure
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
    titles = {"alphabeta|adversarial": "Minimax robot vs adversarial rival",
              "expectimax|adversarial": "Expectimax robot vs adversarial rival",
              "alphabeta|random": "Minimax robot vs random pedestrian",
              "expectimax|random": "Expectimax robot vs random pedestrian"}
    for ax, key in zip(axes, titles):
        draw_grid(ax, g.grid)
        T = trajs[key]
        rp = np.array([s[0] for s in T])
        op = np.array([s[1] for s in T])
        ax.plot(rp[:, 1], rp[:, 0], color=PALETTE["teal"], lw=2.5, marker="o", ms=3)
        ax.plot(op[:, 1] + 0.08, op[:, 0] + 0.08, color=PALETTE["red"], lw=1.8, ls="--", marker="x", ms=4)
        for pos, t, c in [(g.robot0, "R", PALETTE["teal"]), (g.opp0, "O", PALETTE["red"]),
                          (g.goal, "G", PALETTE["orange"])]:
            ax.add_patch(plt.Circle((pos[1], pos[0]), 0.4, color=c, zorder=5))
            ax.text(pos[1], pos[0], t, ha="center", va="center", color="white", fontweight="bold", zorder=6)
        last = T[-1]
        outcome = "DELIVERED" if last[0] == g.goal else ("COLLISION" if last[0] == last[1] else "TIME OUT")
        ax.set_title(f"{titles[key]}\n{outcome} after {last[2]} robot moves", fontsize=10)
    fig.legend(handles=[Line2D([0], [0], color=PALETTE["teal"], lw=2.5, label="robot (MAX)"),
                        Line2D([0], [0], color=PALETTE["red"], lw=1.8, ls="--", label="opponent")],
               loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(f"{FIG}/09_contested_delivery_games.png")
    plt.close(fig)

    # results bars
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    keys = ["alphabeta|adversarial", "expectimax|adversarial", "alphabeta|random", "expectimax|random"]
    labels = ["Minimax\nvs rival", "Expectimax\nvs rival", "Minimax\nvs pedestrian", "Expectimax\nvs pedestrian"]
    cols = [PALETTE["teal"], PALETTE["purple"], PALETTE["teal"], PALETTE["purple"]]
    for ax, metric, title in [(axes[0], "avg_score", "Average score (win = 100 - moves, crash = -100)"),
                              (axes[1], "win_rate", "Delivery success rate")]:
        vals = [sims[k][metric] for k in keys]
        b = ax.bar(labels, vals, color=cols)
        ax.bar_label(b, fmt="%.2f" if metric == "win_rate" else "%.1f", fontsize=9)
        ax.set_title(title)
        ax.axhline(0, color="#333", lw=0.8)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/10_adversarial_results.png")
    plt.close(fig)

    json.dump(out, open(f"{RES}/adversarial_results.json", "w"), indent=1, default=str)
    return out


if __name__ == "__main__":
    o = main()
    print(o["tree"]["minimax_values"], o["tree"]["expectimax_values"])
    for k, v in o["nodes_vs_depth"].items():
        print(k, [(r["depth"], r["nodes"], r["action"], r["value"]) for r in v])
    print(json.dumps(o["simulation"], indent=1))
