"""
dataset.py - Builds the "Delivery Missions" dataset used by every machine-learning
part of the project.

Why a simulated dataset?  Real delivery-robot fleet logs (Starship, Kiwibot, ...)
are proprietary. We therefore COLLECT our own data by running the robot in our
city simulator: for every mission we
   1. generate a random city map (grid_world.random_city),
   2. plan the route with A* (search.py)  -> distance, congested cells, turns,
   3. draw the mission conditions (package weight, battery, rain, crowd, hour),
   4. simulate the real travel time with a physical model + random incidents,
   5. compare it with the time promised to the customer.

Each row is one mission. Targets:
   delivery_time_min  (regression, used for Gradient Descent)
   on_time            (+1 on time / -1 late, used by the Perceptron)
   status             (0 on time, 1 late <= 5 min, 2 very late > 5 min; used by the NN)
"""
import csv
import random

import numpy as np

from grid_world import random_city
from search import DeliveryProblem, graph_search, h_manhattan

FEATURES = ["distance_cells", "congested_cells", "n_turns", "package_kg",
            "battery_pct", "rain_mm_h", "crowd_density", "hour"]
STATUS_NAMES = ["on time", "late", "very late"]


def count_turns(actions):
    return sum(1 for a, b in zip(actions, actions[1:]) if a != b)


def simulate_mission(rng, world):
    """Pick a random origin/destination in `world`, plan with A*, draw the
    conditions and simulate the true delivery time."""
    free = world.free_cells()
    while True:
        start, goal = rng.sample(free, 2)
        res = graph_search(DeliveryProblem(world, start, goal), "astar", h_manhattan, record=False)
        if res["found"] and res["length"] >= 6:
            break
    path, actions = res["path"], res["actions"]
    distance = res["length"]
    congested = sum(1 for p in path[1:] if world.grid[p[0]][p[1]] == "~")
    turns = count_turns(actions)

    hour = rng.randint(7, 22)
    rush = 1.0 if hour in (8, 9, 12, 13, 17, 18, 19) else 0.0
    crowd = min(1.0, max(0.0, rng.gauss(0.25 + 0.4 * rush, 0.15)))
    weight = round(rng.uniform(0.2, 12.0), 2)
    battery = round(rng.uniform(10, 100), 1)
    rain = 0.0 if rng.random() < 0.6 else round(min(20.0, rng.expovariate(1 / 4.0)), 2)

    # ---- physical travel-time model (minutes); 1 cell = 50 m -----------------
    t = 0.55 * distance                                   # cruising
    t += 0.9 * congested * (1 + 1.5 * crowd)              # slow in crowded streets
    t += 0.12 * turns                                     # braking / turning
    t *= 1 + 0.025 * weight                               # heavy parcels are slower
    t *= 1 + 0.03 * rain                                  # rain -> slower, careful driving
    if battery < 35 and distance > 20:                    # NON-LINEAR interaction:
        t += 9.0                                          # must stop at a charging station
    if weight > 9 and rain > 6:                           # heavy + heavy rain: covers & checks
        t += 4.0
    t += rng.gauss(0, 1.2)                                # sensor/traffic noise
    if rng.random() < 0.05:                               # rare incident (blocked road...)
        t += rng.uniform(4, 12)
    t = max(t, 0.5 * distance)

    promised = 0.60 * distance + 4.0                      # time promised by the app
    delay = t - promised
    status = 0 if delay <= 0 else (1 if delay <= 5 else 2)
    return dict(distance_cells=distance, congested_cells=congested, n_turns=turns,
                package_kg=weight, battery_pct=battery, rain_mm_h=rain,
                crowd_density=round(crowd, 3), hour=hour,
                promised_min=round(promised, 2), delivery_time_min=round(t, 2),
                delay_min=round(delay, 2), on_time=1 if delay <= 0 else -1, status=status)


def build_dataset(n=3000, n_maps=25, seed=42, path=None):
    rng = random.Random(seed)
    worlds = [random_city(H=24, W=24, wall_density=0.2, n_congested_blobs=16, seed=seed + k)
              for k in range(n_maps)]
    rows = []
    for i in range(n):
        row = simulate_mission(rng, worlds[i % n_maps])
        row = {"mission_id": i, "map_id": i % n_maps, **row}
        rows.append(row)
    if path:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows


def load_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return rows


def to_arrays(rows):
    X = np.array([[float(r[k]) for k in FEATURES] for r in rows])
    y_time = np.array([float(r["delivery_time_min"]) for r in rows])
    y_bin = np.array([int(r["on_time"]) for r in rows])
    y_cls = np.array([int(r["status"]) for r in rows])
    return X, y_time, y_bin, y_cls


def split(n, seed=0, frac=(0.7, 0.15, 0.15)):
    """Random train / validation / test index split."""
    idx = np.random.default_rng(seed).permutation(n)
    a = int(frac[0] * n)
    b = a + int(frac[1] * n)
    return idx[:a], idx[a:b], idx[b:]


class Standardizer:
    """z-score scaling: x' = (x - mean) / std, fitted on the TRAINING set only."""

    def fit(self, X):
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-12
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd
