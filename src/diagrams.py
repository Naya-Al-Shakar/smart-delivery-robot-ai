"""Explanatory diagrams: system architecture, agent loop, network architecture, CNN architecture."""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from plot_style import PALETTE

FIG = os.environ.get("FIG_DIR", "../figures")
os.makedirs(FIG, exist_ok=True)


def box(ax, x, y, w, h, text, fc, tc="white", fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs, wrap=True)


def arrow(ax, a, b, color="#444", text=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.6,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12, text, ha="center", fontsize=8.5, color="#333")


def architecture():
    fig, ax = plt.subplots(figsize=(13, 6.3))
    ax.set_xlim(0, 13)
    ax.set_ylim(0.3, 6.3)
    ax.axis("off")
    # environment
    box(ax, 0.2, 2.0, 2.4, 2.4, "ENVIRONMENT\ncity grid, buildings,\ncongested streets,\nrival robot,\npedestrians,\ndoor plates", PALETTE["navy"], fs=9.5)
    # sensors
    box(ax, 3.2, 4.6, 2.3, 1.2, "SENSORS\nGPS / map, lidar,\ncamera, battery,\nweather feed", PALETTE["sky"], tc="#1B2A41", fs=9)
    # brain modules
    box(ax, 5.9, 4.85, 3.5, 1.0, "Route planner\nBFS / DFS / UCS / A* (Part C)", PALETTE["teal"], fs=9)
    box(ax, 5.9, 3.65, 3.5, 1.0, "Interaction planner\nMinimax, alpha-beta,\nExpectimax (Part D)", PALETTE["teal"], fs=9)
    box(ax, 5.9, 2.45, 3.5, 1.0, "Delay predictor\nPerceptron, GD, Neural Net (E-G, I)", PALETTE["teal"], fs=9)
    box(ax, 5.9, 1.25, 3.5, 1.0, "Door-number reader\nCNN (Part H)", PALETTE["teal"], fs=9)
    ax.text(7.6, 6.05, "AGENT PROGRAM (the robot's 'brain')", ha="center", fontweight="bold", fontsize=10)
    # actuators
    box(ax, 9.8, 2.6, 2.9, 1.9, "ACTUATORS\nwheels (Up/Down/Left/Right),\nbrakes, compartment lock,\napp notification\n(\"you will be late\")",
        PALETTE["orange"], fs=9)
    arrow(ax, (2.6, 3.9), (3.2, 5.0), text="percepts")
    arrow(ax, (5.5, 5.2), (5.9, 5.35))
    arrow(ax, (5.5, 5.0), (5.9, 4.15))
    arrow(ax, (5.5, 4.8), (5.9, 2.95))
    arrow(ax, (5.5, 4.7), (5.9, 1.75))
    for y in (5.35, 4.15, 2.95, 1.75):
        arrow(ax, (9.4, y), (9.8, 3.55))
    ax.plot([11.25, 11.25, 1.4], [2.6, 0.55, 0.55], color="#444", lw=1.6)
    arrow(ax, (1.4, 0.55), (1.4, 2.0))
    ax.text(6.3, 0.68, "actions change the environment (next percept)", ha="center", fontsize=9, color="#333")
    fig.savefig(f"{FIG}/00_system_architecture.png")
    plt.close(fig)


def nn_diagram(sizes=(8, 16, 8, 3), path="16_nn_architecture.png"):
    names_in = ["distance", "congested", "turns", "weight", "battery", "rain", "crowd", "hour"]
    names_out = ["on time", "late", "very late"]
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.axis("off")
    xs = [0, 4.5, 9, 13.5]
    pos = []
    for L, (n, x) in enumerate(zip(sizes, xs)):
        ys = [(n - 1) / 2 - i for i in range(n)]
        ys = [y * (8.0 / max(sizes)) * 1.6 for y in ys]
        pos.append([(x, y) for y in ys])
    for L in range(len(pos) - 1):
        for a in pos[L]:
            for b in pos[L + 1]:
                ax.plot([a[0], b[0]], [a[1], b[1]], color="#B0BEC5", lw=0.4, zorder=1)
    cols = [PALETTE["sky"], PALETTE["teal"], PALETTE["teal"], PALETTE["orange"]]
    for L, layer in enumerate(pos):
        for i, (x, y) in enumerate(layer):
            ax.add_patch(plt.Circle((x, y), 0.22, color=cols[L], zorder=3))
            if L == 0:
                ax.text(x - 0.35, y, names_in[i], ha="right", va="center", fontsize=9)
            if L == 3:
                ax.text(x + 0.35, y, names_out[i], ha="left", va="center", fontsize=9)
    labels = ["Input layer\n8 features", "Hidden layer 1\n16 neurons, ReLU", "Hidden layer 2\n8 neurons, ReLU",
              "Output layer\n3 neurons, Softmax"]
    top = max(p[1] for p in pos[1]) + 0.8
    for x, t in zip(xs, labels):
        ax.text(x, top, t, ha="center", fontsize=10, fontweight="bold")
    ax.text(6.75, min(p[1] for p in pos[1]) - 1.3,
            "Forward:  z = a W + b,  a = g(z)   |   Backward: dW = a_prev^T dz,  dz_prev = (dz W^T) * g'(z_prev)\n"
            "Parameters: 8x16+16 + 16x8+8 + 8x3+3 = 307",
            ha="center", fontsize=9.5, color="#333")
    ax.set_xlim(-2.5, 16)
    ax.set_ylim(min(p[1] for p in pos[1]) - 1.7, top + 0.8)
    ax.set_aspect("equal")
    fig.savefig(f"{FIG}/{path}")
    plt.close(fig)


def cnn_diagram():
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    stages = [("Input\n1 x 8 x 8", PALETTE["sky"], "#1B2A41"),
              ("Conv 3x3\n8 filters + ReLU\n8 x 8 x 8", PALETTE["teal"], "white"),
              ("MaxPool 2x2\n8 x 4 x 4", PALETTE["navy"], "white"),
              ("Conv 3x3\n16 filters + ReLU\n16 x 4 x 4", PALETTE["teal"], "white"),
              ("MaxPool 2x2\n16 x 2 x 2", PALETTE["navy"], "white"),
              ("Flatten\n64", PALETTE["grey"], "white"),
              ("Fully connected\n32 + ReLU", PALETTE["purple"], "white"),
              ("Output\n10 (Softmax)\ndigit 0-9", PALETTE["orange"], "white")]
    w = 1.35
    for i, (t, c, tc) in enumerate(stages):
        x = 0.15 + i * 1.6
        box(ax, x, 1.0, w, 1.7, t, c, tc=tc, fs=8.5)
        if i:
            arrow(ax, (x - 0.25, 1.85), (x, 1.85))
    ax.text(3.3, 0.45, "feature extraction (local patterns: strokes, curves)", ha="center", fontsize=9, color="#333")
    ax.text(10.6, 0.45, "classification", ha="center", fontsize=9, color="#333")
    ax.text(6.5, 3.2, "Door-number CNN: 2 convolution blocks + 2 fully connected layers", ha="center",
            fontweight="bold")
    fig.savefig(f"{FIG}/23_cnn_architecture.png")
    plt.close(fig)


def main():
    architecture()
    nn_diagram()
    cnn_diagram()


if __name__ == "__main__":
    main()
