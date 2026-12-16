"""
adversarial.py - Decision making when ANOTHER agent affects the outcome.

Part 1. A small explicit game tree (Robot = MAX chooses a route, the Rival = MIN
        chooses where to cause trouble). Minimax, Alpha-Beta (with a full
        step-by-step trace) and Expectimax on the same tree.

Part 2. "Contested Delivery" grid game.
        MAX  = our delivery robot: wants to reach the customer door fast.
        MIN  = a rival interceptor robot: wants to block / bump into ours.
        CHANCE (Expectimax) = a pedestrian that walks at random.
        Depth-limited Minimax, Alpha-Beta and Expectimax with an evaluation
        function; we count the nodes each algorithm visits and simulate games.
"""
import math
import random
from collections import deque

# =============================================================================
# Part 1 - explicit tree
# =============================================================================
# Robot chooses one of three routes; then the rival (or chance) chooses an event.
# Leaf = delivery score (higher is better for the robot, e.g. 20 - minutes late).
ROUTE_TREE = {
    "Main Ave (A)":    [("blocked lane", 8), ("red lights", 12), ("clear", 10)],
    "Market St (B)":   [("crowd", 5), ("clear", 15), ("road works", 9)],
    "Riverside (C)":   [("clear", 14), ("closed gate", 6), ("wind", 11)],
}
EVENT_PROBS = [0.5, 0.3, 0.2]  # used by Expectimax: probability of each event


def tree_minimax():
    vals = {r: min(v for _, v in kids) for r, kids in ROUTE_TREE.items()}
    best = max(vals, key=vals.get)
    return best, vals


def tree_expectimax(probs=EVENT_PROBS):
    vals = {r: sum(p * v for p, (_, v) in zip(probs, kids)) for r, kids in ROUTE_TREE.items()}
    best = max(vals, key=vals.get)
    return best, vals


def tree_alphabeta_trace():
    """Alpha-beta on ROUTE_TREE written out step by step (course table format)."""
    trace, pruned = [], []
    alpha, beta = -math.inf, math.inf
    trace.append(("Root", "MAX", alpha, beta, "-", "start: alpha=-inf, beta=+inf"))
    best_val, best_route = -math.inf, None
    for route, kids in ROUTE_TREE.items():
        a, b = alpha, beta
        trace.append((route, "MIN", a, b, "-", "inherits (alpha, beta) from Root"))
        v = math.inf
        for i, (ev, leaf) in enumerate(kids):
            v = min(v, leaf)
            old_b = b
            b = min(b, v)
            trace.append((f"{route} / {ev}", "leaf", a, old_b, leaf,
                          f"beta = min({fmt(old_b)}, {leaf}) = {fmt(b)}"))
            if b <= a:
                rest = kids[i + 1:]
                for ev2, leaf2 in rest:
                    pruned.append((route, ev2, leaf2))
                trace.append((route, "MIN", a, b, v,
                              f"PRUNE: beta={fmt(b)} <= alpha={fmt(a)} -> skip "
                              + ", ".join(f"{e}({l})" for e, l in rest)))
                break
        old_alpha = alpha
        if v > best_val:
            best_val, best_route = v, route
        alpha = max(alpha, v)
        trace.append(("Root", "MAX", old_alpha, beta, v,
                      f"alpha = max({fmt(old_alpha)}, {v}) = {fmt(alpha)}"))
    return best_route, best_val, trace, pruned


def fmt(x):
    if x == math.inf:
        return "+inf"
    if x == -math.inf:
        return "-inf"
    return f"{x:g}"


# =============================================================================
# Part 2 - Contested Delivery grid game
# =============================================================================
MOVES = {"Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1), "Stay": (0, 0)}

ARENA = [
    "#############",
    "#...........#",
    "#.#########.#",
    "#.#.......#.#",
    "#.#.......#.#",
    "#R....O....G#",
    "#.#.......#.#",
    "#.#.......#.#",
    "#.#########.#",
    "#...........#",
    "#############",
]

WIN, LOSE = 100.0, -100.0


class DeliveryGame:
    """state = (robot_pos, opp_pos, turns_used, player_to_move)  player 0=robot(MAX), 1=opponent."""

    def __init__(self, arena=ARENA, max_turns=30):
        self.grid = [list(r) for r in arena]
        self.H, self.W = len(self.grid), len(self.grid[0])
        for r in range(self.H):
            for c in range(self.W):
                ch = self.grid[r][c]
                if ch == "R":
                    self.robot0 = (r, c)
                elif ch == "O":
                    self.opp0 = (r, c)
                elif ch == "G":
                    self.goal = (r, c)
        self.max_turns = max_turns
        self.dist_goal = self._bfs(self.goal)
        self._dist_cache = {}

    def _bfs(self, src):
        d = {src: 0}
        q = deque([src])
        while q:
            p = q.popleft()
            for m in ("Up", "Down", "Left", "Right"):
                n = (p[0] + MOVES[m][0], p[1] + MOVES[m][1])
                if self.grid[n[0]][n[1]] != "#" and n not in d:
                    d[n] = d[p] + 1
                    q.append(n)
        return d

    def dist(self, a, b):
        if a not in self._dist_cache:
            self._dist_cache[a] = self._bfs(a)
        return self._dist_cache[a][b]

    def initial_state(self):
        return (self.robot0, self.opp0, 0, 0)

    def legal(self, state):
        r, o, t, p = state
        pos = r if p == 0 else o
        acts = []
        for m, (dr, dc) in MOVES.items():
            n = (pos[0] + dr, pos[1] + dc)
            if self.grid[n[0]][n[1]] == "#":
                continue
            if p == 0 and m == "Stay":
                continue          # the robot always moves (keeps the game finite & lively)
            if p == 1 and n == self.goal:
                continue          # the opponent may not stand on the customer's door
            acts.append(m)
        return acts

    def result(self, state, a):
        r, o, t, p = state
        dr, dc = MOVES[a]
        if p == 0:
            return ((r[0] + dr, r[1] + dc), o, t + 1, 1)
        return (r, (o[0] + dr, o[1] + dc), t, 0)

    def is_terminal(self, state):
        r, o, t, p = state
        return r == self.goal or r == o or t >= self.max_turns

    def utility(self, state):
        r, o, t, p = state
        if r == o:
            return LOSE                       # collision: package damaged
        if r == self.goal:
            return WIN - t                    # faster delivery = higher score
        return -50.0                          # ran out of time

    def evaluate(self, state):
        """Evaluation function for non-terminal cut-off states (higher = better for robot).
        e(s) = 60 - t - 3*d_goal + 4*min(d_opp, 3)
          d_goal : true maze distance robot -> door (BFS)
          d_opp  : maze distance robot <-> opponent (danger if small)."""
        r, o, t, p = state
        d_goal = self.dist_goal[r]
        d_opp = self.dist(r, o)
        return 60 - t - 3 * d_goal + 4 * min(d_opp, 3)


class Counter:
    def __init__(self):
        self.n = 0


def minimax(game, state, depth, cnt):
    cnt.n += 1
    if game.is_terminal(state):
        return game.utility(state)
    if depth == 0:
        return game.evaluate(state)
    vals = [minimax(game, game.result(state, a), depth - 1, cnt) for a in game.legal(state)]
    return max(vals) if state[3] == 0 else min(vals)


def alphabeta(game, state, depth, alpha, beta, cnt):
    cnt.n += 1
    if game.is_terminal(state):
        return game.utility(state)
    if depth == 0:
        return game.evaluate(state)
    if state[3] == 0:                       # MAX node (robot)
        v = -math.inf
        for a in game.legal(state):
            v = max(v, alphabeta(game, game.result(state, a), depth - 1, alpha, beta, cnt))
            if v >= beta:
                return v                    # beta cut-off
            alpha = max(alpha, v)
        return v
    v = math.inf                            # MIN node (opponent)
    for a in game.legal(state):
        v = min(v, alphabeta(game, game.result(state, a), depth - 1, alpha, beta, cnt))
        if v <= alpha:
            return v                        # alpha cut-off
        beta = min(beta, v)
    return v


def expectimax(game, state, depth, cnt):
    """Opponent node = CHANCE node: uniform average over its legal moves."""
    cnt.n += 1
    if game.is_terminal(state):
        return game.utility(state)
    if depth == 0:
        return game.evaluate(state)
    acts = game.legal(state)
    vals = [expectimax(game, game.result(state, a), depth - 1, cnt) for a in acts]
    if state[3] == 0:
        return max(vals)
    return sum(vals) / len(vals)


def choose(game, state, algo="alphabeta", depth=4):
    """Return (best_action, value, nodes_visited) for the robot (MAX) at `state`."""
    cnt = Counter()
    best_a, best_v = None, -math.inf
    alpha, beta = -math.inf, math.inf
    for a in game.legal(state):
        s2 = game.result(state, a)
        if algo == "minimax":
            v = minimax(game, s2, depth - 1, cnt)
        elif algo == "alphabeta":
            v = alphabeta(game, s2, depth - 1, alpha, beta, cnt)
            alpha = max(alpha, v)
        elif algo == "expectimax":
            v = expectimax(game, s2, depth - 1, cnt)
        else:
            raise ValueError(algo)
        if v > best_v:
            best_a, best_v = a, v
    return best_a, best_v, cnt.n + 1


# ------------------------------------------------------------- opponents
def opponent_adversarial(game, state, depth=4):
    """MIN player: picks the move minimising the robot's (alpha-beta) value."""
    best_a, best_v = None, math.inf
    for a in game.legal(state):
        cnt = Counter()
        v = alphabeta(game, game.result(state, a), depth - 1, -math.inf, math.inf, cnt)
        if v < best_v:
            best_a, best_v = a, v
    return best_a


def opponent_random(game, state, rng):
    return rng.choice(game.legal(state))


def play(game, robot_algo, opponent, depth=4, seed=0, record=False):
    rng = random.Random(seed)
    s = game.initial_state()
    traj = [s]
    nodes = 0
    while not game.is_terminal(s):
        if s[3] == 0:
            a, _, n = choose(game, s, robot_algo, depth)
            nodes += n
        else:
            a = opponent_adversarial(game, s, depth) if opponent == "adversarial" \
                else opponent_random(game, s, rng)
        s = game.result(s, a)
        traj.append(s)
    out = dict(score=game.utility(s), win=s[0] == game.goal, crash=s[0] == s[1],
               turns=s[2], robot_nodes=nodes)
    if record:
        out["trajectory"] = traj
    return out
