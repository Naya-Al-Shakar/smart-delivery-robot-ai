"""
search.py - Uninformed and informed GRAPH search for the delivery robot.

All four course algorithms share ONE skeleton (the general graph-search of the
course): a FRONTIER of nodes waiting to be expanded and an EXPLORED set of
states already expanded. Only the STRATEGY that picks the next node changes:

    BFS    frontier = FIFO queue          -> shallowest node first
    DFS    frontier = LIFO stack          -> deepest node first
    UCS    frontier = priority queue on g(n)          (path cost so far)
    A*     frontier = priority queue on f(n)=g(n)+h(n)
    Greedy frontier = priority queue on h(n) only   (extra, for comparison)

A node stores: state, parent, action, g (path cost) and depth.
The goal test is applied when a node is SELECTED for expansion (this is what
makes UCS and A* optimal).
"""
import heapq
import itertools
import time
from collections import deque


class Node:
    __slots__ = ("state", "parent", "action", "g", "depth")

    def __init__(self, state, parent=None, action=None, g=0, depth=0):
        self.state, self.parent, self.action, self.g, self.depth = state, parent, action, g, depth

    def path(self):
        n, states, actions = self, [], []
        while n is not None:
            states.append(n.state)
            if n.action is not None:
                actions.append(n.action)
            n = n.parent
        return states[::-1], actions[::-1]


class SearchProblem:
    """Abstract problem: initial state, actions/transitions, goal test, step cost."""

    def initial_state(self):
        raise NotImplementedError

    def is_goal(self, s):
        raise NotImplementedError

    def successors(self, s):
        """Yield (action, next_state, step_cost)."""
        raise NotImplementedError


class DeliveryProblem(SearchProblem):
    """Single delivery: go from the depot to one customer door.
    state = (row, col)."""

    def __init__(self, world, start, goal):
        self.world, self.start, self.goal = world, start, goal

    def initial_state(self):
        return self.start

    def is_goal(self, s):
        return s == self.goal

    def successors(self, s):
        return self.world.successors(s)


class MultiDeliveryProblem(SearchProblem):
    """Deliver ALL packages (any order), then optionally return to the depot.
    state = (row, col, remaining) where remaining is a frozenset of package cells.
    A package is delivered as soon as the robot enters its cell."""

    def __init__(self, world, start, packages, return_to_depot=False):
        self.world, self.start = world, start
        self.packages = frozenset(packages)
        self.return_to_depot = return_to_depot

    def initial_state(self):
        return (self.start[0], self.start[1], self.packages - {self.start})

    def is_goal(self, s):
        r, c, rem = s
        if rem:
            return False
        return (r, c) == self.start if self.return_to_depot else True

    def successors(self, s):
        r, c, rem = s
        for a, (nr, nc), cost in self.world.successors((r, c)):
            yield a, (nr, nc, rem - {(nr, nc)}), cost


# ----------------------------------------------------------------- heuristics
def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def h_zero(state, problem):
    return 0


def h_manhattan(state, problem):
    """Admissible: every move changes |dr|+|dc| by at most 1 and costs >= 1."""
    return manhattan(state, problem.goal)


def h_euclid(state, problem):
    g = problem.goal
    return ((state[0] - g[0]) ** 2 + (state[1] - g[1]) ** 2) ** 0.5


def make_weighted(h, w):
    """Inflated heuristic w*h (w>1 -> NOT admissible, faster but may be suboptimal)."""
    def hw(state, problem):
        return w * h(state, problem)
    hw.__name__ = f"{w}x{h.__name__}"
    return hw


def h_multi_max(state, problem):
    """Multi-delivery: distance to the FARTHEST remaining package (admissible)."""
    r, c, rem = state
    targets = set(rem)
    if not targets:
        return manhattan((r, c), problem.start) if problem.return_to_depot else 0
    return max(manhattan((r, c), p) for p in targets)


def h_multi_mst(state, problem):
    """Multi-delivery: weight of the Minimum Spanning Tree (Manhattan) joining
    the robot and every remaining package (+ depot if we must return).
    Any route visiting all these points is a spanning connected structure, so
    its length >= MST length  ->  admissible, and much better informed than max."""
    r, c, rem = state
    pts = [(r, c)] + list(rem)
    if problem.return_to_depot and rem:
        pts.append(problem.start)
    if len(pts) == 1:
        return manhattan((r, c), problem.start) if problem.return_to_depot else 0
    # Prim's algorithm
    in_tree = {0}
    best = {i: manhattan(pts[0], pts[i]) for i in range(1, len(pts))}
    total = 0
    while best:
        j = min(best, key=best.get)
        total += best.pop(j)
        in_tree.add(j)
        for k in best:
            best[k] = min(best[k], manhattan(pts[j], pts[k]))
    return total


# --------------------------------------------------------------- the skeleton
def graph_search(problem, strategy="bfs", h=None, record=True, max_expansions=10**7):
    """Generic GRAPH-SEARCH. strategy in {bfs, dfs, ucs, astar, greedy}.
    Returns a dict with the solution and performance statistics."""
    t0 = time.perf_counter()
    h = h or h_zero
    counter = itertools.count()  # tie-breaker -> deterministic behaviour
    start = Node(problem.initial_state())

    if strategy == "bfs":
        frontier = deque([start])
        pop = frontier.popleft
        push = frontier.append
    elif strategy == "dfs":
        frontier = [start]
        pop = frontier.pop
        push = frontier.append
    else:
        frontier = []

        def priority(n):
            if strategy == "ucs":
                return n.g
            if strategy == "astar":
                return n.g + h(n.state, problem)
            if strategy == "greedy":
                return h(n.state, problem)
            raise ValueError(strategy)

        def push(n):
            heapq.heappush(frontier, (priority(n), next(counter), n))

        def pop():
            return heapq.heappop(frontier)[2]
        push(start)

    explored = set()
    best_g = {start.state: 0}           # cheapest g seen for a state on the frontier
    in_frontier = {start.state}          # for BFS/DFS duplicate detection
    expansion_order = []
    expanded = 0
    generated = 1
    max_frontier = 1

    while frontier:
        node = pop()
        s = node.state
        if s in explored:                # stale duplicate in a priority queue
            continue
        if strategy in ("ucs", "astar", "greedy") and node.g > best_g.get(s, float("inf")):
            continue
        if problem.is_goal(s):
            states, actions = node.path()
            return dict(found=True, strategy=strategy, heuristic=h.__name__,
                        path=states, actions=actions, cost=node.g, length=len(actions),
                        expanded=expanded, generated=generated, max_frontier=max_frontier,
                        expansion_order=expansion_order if record else None,
                        time_ms=(time.perf_counter() - t0) * 1000)
        explored.add(s)
        in_frontier.discard(s)
        expanded += 1
        if record:
            expansion_order.append(s)
        if expanded > max_expansions:
            break
        for a, s2, cost in problem.successors(s):
            if s2 in explored:
                continue
            child = Node(s2, node, a, node.g + cost, node.depth + 1)
            if strategy in ("bfs", "dfs"):
                if s2 in in_frontier and strategy == "bfs":
                    continue
                # DFS: allow re-pushing so the newest (deepest) copy is used
                in_frontier.add(s2)
                push(child)
                generated += 1
            else:
                if child.g < best_g.get(s2, float("inf")):
                    best_g[s2] = child.g
                    push(child)
                    generated += 1
        max_frontier = max(max_frontier, len(frontier))

    return dict(found=False, strategy=strategy, heuristic=h.__name__, path=None, actions=None,
                cost=float("inf"), length=None, expanded=expanded, generated=generated,
                max_frontier=max_frontier, expansion_order=expansion_order,
                time_ms=(time.perf_counter() - t0) * 1000)


def astar_trace(problem, h, max_steps=8):
    """Step-by-step A* trace for the report: for each of the first expansions,
    record the node chosen with its g, h, f and the frontier afterwards."""
    counter = itertools.count()
    s0 = problem.initial_state()
    frontier = [(h(s0, problem), next(counter), s0, 0)]
    best_g = {s0: 0}
    explored = set()
    steps = []
    while frontier and len(steps) < max_steps:
        f, _, s, g = heapq.heappop(frontier)
        if s in explored or g > best_g[s]:
            continue
        explored.add(s)
        children = []
        for a, s2, c in problem.successors(s):
            if s2 in explored:
                continue
            g2 = g + c
            if g2 < best_g.get(s2, float("inf")):
                best_g[s2] = g2
                h2 = h(s2, problem)
                heapq.heappush(frontier, (g2 + h2, next(counter), s2, g2))
                children.append((a, s2, g2, h2, g2 + h2))
        steps.append(dict(expanded=s, g=g, h=h(s, problem), f=f, children=children,
                          frontier=sorted([(ff, ss, gg) for ff, _, ss, gg in frontier
                                           if ss not in explored])[:6]))
        if problem.is_goal(s):
            break
    return steps
