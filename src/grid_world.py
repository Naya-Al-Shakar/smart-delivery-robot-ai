"""
grid_world.py - The environment of the Smart Delivery Robot.

The city is modelled as a 2-D grid of cells:
    '#'  building / wall      -> impassable
    '.'  free road            -> cost 1 to enter
    '~'  congested street     -> cost 4 to enter (crowds, traffic lights, slow sidewalks)
    'D'  depot (robot start)  -> cost 1
    'P'  package destination  -> cost 1 (customer door)

The robot moves in 4 directions (Up, Down, Left, Right). Entering a cell costs
the value of that cell, so the PATH COST of a route is the sum of the costs of
the cells it enters.
"""
import random
from collections import deque

ACTIONS = {"Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1)}
CELL_COST = {".": 1, "~": 4, "D": 1, "P": 1}


class GridWorld:
    def __init__(self, rows):
        # rows: list of equal-length strings
        self.grid = [list(r) for r in rows]
        self.H = len(self.grid)
        self.W = len(self.grid[0])
        self.depot = None
        self.packages = []
        for r in range(self.H):
            for c in range(self.W):
                if self.grid[r][c] == "D":
                    self.depot = (r, c)
                elif self.grid[r][c] == "P":
                    self.packages.append((r, c))

    # ------------------------------------------------------------------ basics
    def in_bounds(self, pos):
        r, c = pos
        return 0 <= r < self.H and 0 <= c < self.W

    def passable(self, pos):
        r, c = pos
        return self.grid[r][c] != "#"

    def cost(self, pos):
        """Cost of ENTERING cell pos."""
        r, c = pos
        return CELL_COST[self.grid[r][c]]

    def successors(self, pos):
        """Transition model: list of (action, next_position, step_cost)."""
        out = []
        r, c = pos
        for a, (dr, dc) in ACTIONS.items():
            nxt = (r + dr, c + dc)
            if self.in_bounds(nxt) and self.passable(nxt):
                out.append((a, nxt, self.cost(nxt)))
        return out

    def free_cells(self):
        return [(r, c) for r in range(self.H) for c in range(self.W)
                if self.grid[r][c] != "#"]

    def bfs_distance_map(self, src):
        """Number of moves from src to every reachable cell (ignores costs)."""
        dist = {src: 0}
        q = deque([src])
        while q:
            p = q.popleft()
            for _, n, _ in self.successors(p):
                if n not in dist:
                    dist[n] = dist[p] + 1
                    q.append(n)
        return dist

    def __str__(self):
        return "\n".join("".join(r) for r in self.grid)


# ---------------------------------------------------------------- generators
def random_city(H=20, W=20, wall_density=0.22, n_congested_blobs=6,
                n_packages=1, seed=0, max_tries=200):
    """Generate a random city map that is guaranteed to be connected
    between the depot and every package."""
    rng = random.Random(seed)
    for _ in range(max_tries):
        g = [["." for _ in range(W)] for _ in range(H)]
        # walls
        for r in range(H):
            for c in range(W):
                if rng.random() < wall_density:
                    g[r][c] = "#"
        # congested blobs (rectangular busy areas)
        for _ in range(n_congested_blobs):
            r0, c0 = rng.randrange(H), rng.randrange(W)
            h, w = rng.randint(2, 5), rng.randint(2, 5)
            for r in range(r0, min(H, r0 + h)):
                for c in range(c0, min(W, c0 + w)):
                    if g[r][c] != "#":
                        g[r][c] = "~"
        free = [(r, c) for r in range(H) for c in range(W) if g[r][c] != "#"]
        depot = rng.choice(free)
        g[depot[0]][depot[1]] = "D"
        world = GridWorld(["".join(r) for r in g])
        reach = world.bfs_distance_map(depot)
        far = [p for p in reach if p != depot and reach[p] >= (H + W) // 3]
        if len(far) < n_packages:
            continue
        for p in rng.sample(far, n_packages):
            g[p[0]][p[1]] = "P"
        return GridWorld(["".join(r) for r in g])
    raise RuntimeError("could not generate a connected map")


# The hand-designed showcase map used throughout the report (14 x 20).
SHOWCASE_MAP = [
    "D...#.......#.......",
    ".##.#.####..#.####..",
    ".#..~~~~~...#....#..",
    ".#.##~##~##.###..#..",
    ".#...~..~.......~~~.",
    ".###.~##~####.#.~#~.",
    "...#.~~~~~..#.#.~#~.",
    "##.#.##.###.#.#.~~~.",
    "...#....#...#.#.....",
    ".#####..#.###.####.#",
    ".......~~~~.....#...",
    ".####.##~##.###.#.#.",
    "....#...~.....#...#.",
    "###.....~..##.....#P",
]

# The multi-package map: same city, three customers to serve.
MULTI_MAP = [
    "D...#.......#.......",
    ".##.#.####..#.####..",
    ".#..~~~~~...#...P#..",
    ".#.##~##~##.###..#..",
    ".#...~..~.......~~~.",
    ".###.~##~####.#.~#~.",
    "...#.~~~~~..#.#.~#~.",
    "##.#.##.###.#.#.~~~.",
    "..P#....#...#.#.....",
    ".#####..#.###.####.#",
    ".......~~~~.....#...",
    ".####.##~##.###.#.#.",
    "....#...~.....#...#.",
    "###.....~..##.....#P",
]

# Tiny 4 x 4 map used for the step-by-step A* hand trace in the report.
TINY_MAP = [
    "D...",
    ".#~.",
    ".#..",
    "~..P",
]
