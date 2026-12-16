"""
play.py - Play with the Smart Delivery Robot in the terminal.

Mode 1: race (default). You control the RIVAL robot (O) and try to block the
delivery robot (R) before it reaches the customer's door (G). The robot plans
with Alpha-Beta (or Minimax / Expectimax) and prints the value it found for
each of its moves, so you can see how it reasons.

    python play.py                        # robot = Alpha-Beta, depth 12
    python play.py --ai expectimax        # robot thinks you move at random (depth 6)
    python play.py --ai minimax           # plain Minimax (depth 6: no pruning, so it cannot go as deep)
    python play.py --depth 6              # Alpha-Beta at depth 6: watch the horizon effect

Alpha-Beta prunes so well that it can look 12 plies ahead (6 robot moves and
6 of yours) in a fraction of a second. At depth 6 the detour around the plaza
looks bad to the robot (it first moves AWAY from the door), so it hesitates
and can run out of time: that is the horizon effect.

    Keys: w = up, a = left, s = down, d = right, x = stay, q = quit (then Enter)

Mode 2: route. Compare BFS, DFS, UCS and A* on the city map: each map shows
the cells the algorithm explored and the route it returned.

    python play.py route                       # depot -> customer on the 14 x 20 city
    python play.py route --start 0,0 --goal 8,2
    python play.py route --random 7            # a random 20 x 20 city (seed 7)
"""
import argparse
import math
import sys

from adversarial import DeliveryGame, alphabeta, minimax, expectimax, Counter
from grid_world import GridWorld, SHOWCASE_MAP, random_city
from search import DeliveryProblem, graph_search, h_manhattan

KEYS = {"w": "Up", "a": "Left", "s": "Down", "d": "Right", "x": "Stay"}


# =============================================================================
# Mode 1 - race against the robot
# =============================================================================
def draw_game(game, state):
    r, o, t, _ = state
    rows = []
    for i in range(game.H):
        line = []
        for j in range(game.W):
            cell = (i, j)
            if cell == r and cell == o:
                line.append("X")                 # collision
            elif cell == r:
                line.append("R")
            elif cell == o:
                line.append("O")
            elif cell == game.goal:
                line.append("G")
            elif game.grid[i][j] == "#":
                line.append("#")
            else:
                line.append(".")
        rows.append(" ".join(line))
    print("\n".join(rows))
    print(f"robot moves used: {t}/{game.max_turns}   robot -> door: {game.dist_goal[r]} cells   "
          f"robot <-> you: {game.dist(r, o)} cells")


def robot_values(game, state, algo, depth):
    """Value of every robot move, each searched with a full window so the printed
    numbers are exact. Returns {action: value} and the number of nodes visited."""
    cnt = Counter()
    vals = {}
    for a in game.legal(state):
        s2 = game.result(state, a)
        if algo == "minimax":
            vals[a] = minimax(game, s2, depth - 1, cnt)
        elif algo == "alphabeta":
            vals[a] = alphabeta(game, s2, depth - 1, -math.inf, math.inf, cnt)
        else:
            vals[a] = expectimax(game, s2, depth - 1, cnt)
    return vals, cnt.n


def ask_move(game, state):
    legal = game.legal(state)
    names = {v: k for k, v in KEYS.items()}
    hint = " ".join(f"{names[m]}={m}" for m in legal)
    while True:
        try:
            k = input(f"your move ({hint}, q=quit): ").strip().lower()
        except EOFError:
            print()
            sys.exit(0)
        if k == "q":
            sys.exit(0)
        if k in KEYS and KEYS[k] in legal:
            return KEYS[k]
        print("  not allowed here (wall, or you may not stand on the door)")


def race(args):
    game = DeliveryGame()
    s = game.initial_state()
    if args.depth is None:
        args.depth = 12 if args.ai == "alphabeta" else 6
    name = {"alphabeta": "Alpha-Beta", "minimax": "Minimax", "expectimax": "Expectimax"}[args.ai]
    print(f"\nYou are O (the rival). The robot R uses {name}, depth {args.depth}. "
          "Stop it from reaching the door G.")
    print("Score for the robot: delivered = 100 - moves, collision = -100, out of time = -50.")
    print("At the depth limit the robot uses the evaluation function "
          "e = 60 - moves - 3 x (distance to door) + 4 x min(distance to you, 3).\n")
    draw_game(game, s)
    while not game.is_terminal(s):
        if s[3] == 0:
            vals, nodes = robot_values(game, s, args.ai, args.depth)
            best = max(vals, key=vals.get)            # first best move, like choose()
            shown = "  ".join(f"{a}={v:.1f}" for a, v in vals.items())
            print(f"\nrobot thinks: {shown}   ({nodes} nodes)  -> {best}")
            s = game.result(s, best)
        else:
            s = game.result(s, ask_move(game, s))
            print()
            draw_game(game, s)
    r, o, t, _ = s
    print()
    if r == o:
        print("Collision! You blocked the robot. Robot score: -100")
    elif r == game.goal:
        print(f"Delivered in {t} moves. Robot score: {game.utility(s):.0f}")
    else:
        print("The robot ran out of time. Robot score: -50")


# =============================================================================
# Mode 2 - compare the search algorithms on a map
# =============================================================================
def parse_cell(text):
    r, c = text.split(",")
    return int(r), int(c)


def draw_search(world, res, start, goal):
    path = set(res["path"] or [])
    explored = set(res["expansion_order"] or [])
    lines = []
    for i in range(world.H):
        row = []
        for j in range(world.W):
            cell, ch = (i, j), world.grid[i][j]
            if cell == start:
                row.append("S")
            elif cell == goal:
                row.append("G")
            elif ch == "#":
                row.append("#")
            elif cell in path:
                row.append("*")
            elif cell in explored:
                row.append("o" if ch != "~" else "O")
            else:
                row.append("~" if ch == "~" else ".")
        lines.append("".join(row))
    return lines


def route(args):
    if args.random is not None:
        world = random_city(H=20, W=20, seed=args.random)
        title = f"random 20 x 20 city (seed {args.random})"
    else:
        world = GridWorld(SHOWCASE_MAP)
        title = "14 x 20 showcase city"
    start = parse_cell(args.start) if args.start else world.depot
    goal = parse_cell(args.goal) if args.goal else world.packages[0]
    for name, cell in (("start", start), ("goal", goal)):
        if not world.in_bounds(cell) or not world.passable(cell):
            sys.exit(f"{name} {cell} is outside the map or inside a building")

    problem = DeliveryProblem(world, start, goal)
    runs = [("BFS", "bfs", None), ("DFS", "dfs", None), ("UCS", "ucs", None), ("A*", "astar", h_manhattan)]
    results = [(n, graph_search(problem, s, h)) for n, s, h in runs]

    print(f"\n{title}: from {start} to {goal}")
    print("S start, G goal, * route, o explored (O = explored congested cell), ~ congested (cost 4), # building\n")
    pics = [draw_search(world, res, start, goal) for _, res in results]
    width = world.W + 4
    for k in range(0, len(results), 2):                 # two maps side by side
        pair = results[k:k + 2]
        print("".join(f"{n:<{width}}" for n, _ in pair))
        for i in range(world.H):
            print("".join(f"{pics[k + j][i]:<{width}}" for j in range(len(pair))))
        print()
    best = min(res["cost"] for _, res in results)
    print(f"{'algorithm':<10}{'cost':>6}{'moves':>7}{'expanded':>10}   optimal?")
    for n, res in results:
        if not res["found"]:
            print(f"{n:<10}{'no route':>6}")
            continue
        print(f"{n:<10}{res['cost']:>6}{res['length']:>7}{res['expanded']:>10}   "
              f"{'yes' if res['cost'] == best else 'no'}")


def main():
    ap = argparse.ArgumentParser(description="Play with the Smart Delivery Robot.")
    ap.add_argument("mode", nargs="?", default="race", choices=["race", "route"])
    ap.add_argument("--ai", default="alphabeta", choices=["minimax", "alphabeta", "expectimax"])
    ap.add_argument("--depth", type=int, default=None,
                    help="search depth in plies (race mode; default 12 for alphabeta, 6 otherwise)")
    ap.add_argument("--start", help="start cell 'row,col' (route mode)")
    ap.add_argument("--goal", help="goal cell 'row,col' (route mode)")
    ap.add_argument("--random", type=int, help="use a random city with this seed (route mode)")
    args = ap.parse_args()
    race(args) if args.mode == "race" else route(args)


if __name__ == "__main__":
    main()
