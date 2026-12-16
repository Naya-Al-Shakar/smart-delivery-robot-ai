"""Shared figure style so every chart in the report and slides looks consistent."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

PALETTE = {
    "navy": "#1B2A41", "teal": "#0F7173", "orange": "#F05D23", "gold": "#E8B04B",
    "sky": "#7FB7BE", "grey": "#8C8C8C", "light": "#EEF2F3", "red": "#C0392B",
    "green": "#2E8B57", "purple": "#6C4F9C",
}
ALGO_COLORS = {"BFS": "#7FB7BE", "DFS": "#8C8C8C", "UCS": "#E8B04B", "A*": "#0F7173",
               "Greedy": "#F05D23"}
# map cells: wall, road, congested
CELL_CMAP = ListedColormap(["#2F3E46", "#FFFFFF", "#F6C28B"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
    "axes.prop_cycle": matplotlib.cycler(color=[PALETTE[k] for k in
                                               ["teal", "orange", "navy", "gold", "purple", "sky", "red", "green"]]),
})


def grid_to_array(world_grid):
    import numpy as np
    code = {"#": 0, ".": 1, "D": 1, "P": 1, "R": 1, "O": 1, "G": 1, "~": 2}
    return np.array([[code[ch] for ch in row] for row in world_grid])


def draw_grid(ax, grid, title=None):
    import numpy as np
    A = grid_to_array(grid)
    ax.imshow(A, cmap=CELL_CMAP, vmin=0, vmax=2)
    H, W = A.shape
    ax.set_xticks(np.arange(-.5, W, 1), minor=True)
    ax.set_yticks(np.arange(-.5, H, 1), minor=True)
    ax.grid(which="minor", color="#CFD8DC", linewidth=0.5)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    if title:
        ax.set_title(title)
    return ax
