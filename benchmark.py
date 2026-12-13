"""
Usage:
    python benchmark.py pruning            # Minimax with vs without Alpha-Beta (H0, H1 and H2)
    python benchmark.py heuristics         # H1 vs H2, H0 vs H1, H0 vs H2 (win rates, time)
    python benchmark.py levels             # Easy / Medium / Hard against each other (win rates)
    python benchmark.py boards             # time per move on different board sizes (H1 and H2)
    python benchmark.py all                # pruning, heuristics, levels, and board sizes

H0 = minimax with no evaluation function (every unfinished position scores 0).
"""

import argparse
import csv
import os
import random
import time
from game import Board
from ai import AI

RESULTS_DIR = "results"

HEURISTIC_IDS = (0, 1, 2)
HEURISTIC_NAMES = {0: "Heuristic 0 (none)", 1: "Heuristic 1", 2: "Heuristic 2"}


# helpers
def next_player(board):
    return 1 if len(board.moves) % 2 == 0 else 2


def random_opening(board, plies, rng):
    c = board.size // 2
    for i in range(plies):
        while True:
            x, y = c + rng.randint(-2, 2), c + rng.randint(-2, 2)
            if board.grid[x][y] == 0:
                break
        board.place(x, y, 1 if i % 2 == 0 else 2)


def play_game(ai_black, ai_white, size, rng, opening_plies=4):
    """Play one full game. Returns (winner, number_of_moves); winner 0 = draw."""
    board = Board(size)
    random_opening(board, opening_plies, rng)
    ais = {1: ai_black, 2: ai_white}
    while True:
        p = next_player(board)
        x, y = ais[p].find_best_move(board)
        won = board.is_win(x, y, p)
        board.place(x, y, p)
        if won:
            return p, len(board.moves)
        if board.is_full():
            return 0, len(board.moves)


def print_table(title, header, rows):
    print(f"\n=== {title} ===")
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(header)]
    line = "  ".join(str(h).ljust(w) for h, w in zip(header, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))


def save_csv(name, header, rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"[saved] {path}")


def get_plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(RESULTS_DIR, exist_ok=True)
        return plt
    except ImportError:
        print("[info] matplotlib not installed - skipping charts (pip install matplotlib)")
        return None


# 1) pruning
def make_position(size, seed, extra_plies):
    random.seed(seed)
    rng = random.Random(seed)
    board = Board(size)
    random_opening(board, 4, rng)
    for _ in range(extra_plies):
        p = next_player(board)
        x, y = AI("Medium", player=p).find_best_move(board)
        won = board.is_win(x, y, p)
        board.place(x, y, p)
        if won:
            return None
    return board


def exp_pruning(size, positions, max_depth, candidates):
    """Same positions, same candidate set, same move ordering: only alpha-beta ON vs OFF changes,
    evaluated separately for Heuristic 0 (none), Heuristic 1 and Heuristic 2."""
    boards = []
    for i in range(positions):
        b = make_position(size, seed=i, extra_plies=4 + 2 * (i % 4))
        if b is not None:
            boards.append(b)

    header = ["heuristic", "depth", "nodes (no AB)", "nodes (AB)", "nodes saved %",
              "time no AB (s)", "time AB (s)", "speed-up x", "same best score"]
    rows = []
    for h in HEURISTIC_IDS:
        for depth in range(1, max_depth + 1):
            if h == 0 and depth > 3:            # H0 has no candidate limit: too slow
                continue
            n_off = n_on = t_off = t_on = 0.0
            used = matches = 0
            for b in boards:
                p = next_player(b)
                on = AI("Medium", player=p, use_pruning=True, heuristic=h)
                off = AI("Medium", player=p, use_pruning=False, heuristic=h)
                for ai in (on, off):
                    ai.depth = depth
                    ai.candidates = candidates
                    ai.pick_from = 1

                t = time.perf_counter()
                on.find_best_move(b)
                dt_on = time.perf_counter() - t
                t = time.perf_counter()
                off.find_best_move(b)
                dt_off = time.perf_counter() - t

                if on.nodes == 0:
                    continue
                used += 1
                n_on += on.nodes
                n_off += off.nodes
                t_on += dt_on
                t_off += dt_off
                matches += (on.last_score is not None and on.last_score == off.last_score)
            if used == 0:
                continue
            rows.append([f"H{h}", depth, round(n_off / used), round(n_on / used),
                         round(100 * (1 - n_on / n_off), 1),
                         round(t_off / used, 3), round(t_on / used, 3),
                         round(t_off / t_on, 1) if t_on > 0 else 0.0, f"{matches}/{used}"])
            print(f"  H{h} depth {depth} done ({used} positions)", flush=True)

    print_table(f"Alpha-Beta vs plain Minimax ({size}x{size}, {candidates} candidates/node)", header, rows)
    save_csv("pruning.csv", header, rows)

    plt = get_plt()
    if plt and rows:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
        w = 0.38
        for idx, h in enumerate(HEURISTIC_IDS):
            ax = axes[idx]
            h_rows = [r for r in rows if r[0] == f"H{h}"]
            depths = [r[1] for r in h_rows]
            ax.bar([d - w / 2 for d in depths], [r[2] for r in h_rows], w, label="Minimax (no pruning)")
            ax.bar([d + w / 2 for d in depths], [r[3] for r in h_rows], w, label="Minimax + Alpha-Beta")
            ax.set_yscale("log")
            ax.set_xticks(depths)
            ax.set_xlabel("search depth (plies)")
            ax.set_title(HEURISTIC_NAMES[h])
            if idx == 0:
                ax.set_ylabel("nodes visited per move (log scale)")
            ax.legend()
        fig.suptitle("Effect of Alpha-Beta Pruning (H0, H1, H2)")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "pruning.png"), dpi=150)
        print("[saved] results/pruning.png")


# 2) heuristics head-to-head
MATCHUPS = [(1, 2), (0, 1), (0, 2)]     # (A, B): A plays Black first, then colours are swapped


def exp_heuristics(size, games):
    """Heuristic vs heuristic at Medium and Hard (both colours). H0 = minimax without evaluation."""
    header = ["difficulty", "matchup", "A wins", "B wins", "draws", "B win rate %",
              "A avg time (s)", "B avg time (s)", "avg moves"]
    rows = []
    for level in ("Medium", "Hard"):
        for a, b in MATCHUPS:
            wins = {a: 0, b: 0, "draw": 0}
            times = {a: [], b: []}
            total_moves = 0
            for g in range(games):
                for a_is_black in (True, False):
                    random.seed(g)
                    rng = random.Random(g)
                    board = Board(size)
                    random_opening(board, 4, rng)
                    h_map = {1: a if a_is_black else b, 2: b if a_is_black else a}
                    ais = {
                        1: AI(level, player=1, heuristic=h_map[1]),
                        2: AI(level, player=2, heuristic=h_map[2]),
                    }
                    while True:
                        p = next_player(board)
                        h_id = h_map[p]
                        t = time.perf_counter()
                        x, y = ais[p].find_best_move(board)
                        times[h_id].append(time.perf_counter() - t)
                        won = board.is_win(x, y, p)
                        board.place(x, y, p)
                        if won:
                            wins[h_id] += 1
                            total_moves += len(board.moves)
                            break
                        if board.is_full():
                            wins["draw"] += 1
                            total_moves += len(board.moves)
                            break
            played = 2 * games
            avg_a = round(sum(times[a]) / len(times[a]), 3) if times[a] else 0.0
            avg_b = round(sum(times[b]) / len(times[b]), 3) if times[b] else 0.0
            rows.append([level, f"H{a} vs H{b}", wins[a], wins[b], wins["draw"],
                         round(100 * wins[b] / played, 1), avg_a, avg_b,
                         round(total_moves / played, 1)])
            print(f"  H{a} vs H{b} ({level}) done", flush=True)

    print_table(f"Heuristic vs heuristic ({size}x{size}, {2 * games} games per matchup)", header, rows)
    save_csv("heuristics.csv", header, rows)

    plt = get_plt()
    if plt and rows:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        labels = [f"{r[0]}\n{r[1]}" for r in rows]
        a_w = [r[2] for r in rows]
        d = [r[4] for r in rows]
        b_w = [r[3] for r in rows]
        ax.bar(labels, a_w, label="first heuristic wins (A)")
        ax.bar(labels, d, bottom=a_w, label="draws")
        ax.bar(labels, b_w, bottom=[x + y for x, y in zip(a_w, d)], label="second heuristic wins (B)")
        ax.set_ylabel("games")
        ax.set_title("Heuristic head-to-head (H0 = no evaluation)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "heuristics.png"), dpi=150)
        print("[saved] results/heuristics.png")


# 2) levels
def exp_levels(size, games):
    pairs = [("Easy", "Medium"), ("Easy", "Hard"), ("Medium", "Hard")]
    header = ["A", "B", "A wins", "B wins", "draws", "A win rate %", "avg moves"]
    rows = []
    for a, b in pairs:
        wins = {a: 0, b: 0, 0: 0}
        total_moves = 0
        for g in range(games):
            for a_is_black in (True, False):
                random.seed(g)              
                rng = random.Random(g)
                black, white = (a, b) if a_is_black else (b, a)
                winner, n = play_game(AI(black, player=1), AI(white, player=2), size, rng)
                total_moves += n
                if winner == 0:
                    wins[0] += 1
                else:
                    wins[black if winner == 1 else white] += 1
        played = 2 * games
        rows.append([a, b, wins[a], wins[b], wins[0],
                     round(100 * wins[a] / played, 1), round(total_moves / played, 1)])
        print(f"  {a} vs {b} done", flush=True)

    print_table(f"Win rates between levels ({size}x{size}, {2 * games} games per pair)", header, rows)
    save_csv("levels.csv", header, rows)

    plt = get_plt()
    if plt:
        fig, ax = plt.subplots(figsize=(6, 4))
        labels = [f"{r[0]} vs {r[1]}" for r in rows]
        a_w = [r[2] for r in rows]
        d = [r[4] for r in rows]
        b_w = [r[3] for r in rows]
        ax.bar(labels, a_w, label="first AI wins")
        ax.bar(labels, d, bottom=a_w, label="draws")
        ax.bar(labels, b_w, bottom=[x + y for x, y in zip(a_w, d)], label="second AI wins")
        ax.set_ylabel("games")
        ax.set_title("Level vs level results")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "levels.png"), dpi=150)
        print("[saved] results/levels.png")


# 4) board sizes
def exp_boards(sizes, levels, plies):
    header = ["board", "level", "heuristic", "avg time/move (s)", "max time/move (s)", "avg nodes/move", "moves measured"]
    rows = []
    for size in sizes:
        for level in levels:
            for h in (1, 2):
                random.seed(1)
                rng = random.Random(1)
                board = Board(size)
                random_opening(board, 4, rng)
                ais = {1: AI(level, player=1, heuristic=h), 2: AI(level, player=2, heuristic=h)}
                times, nodes = [], []
                for _ in range(plies):
                    p = next_player(board)
                    t = time.perf_counter()
                    x, y = ais[p].find_best_move(board)
                    dt = time.perf_counter() - t
                    if ais[p].nodes > 0:
                        times.append(dt)
                        nodes.append(ais[p].nodes)
                    won = board.is_win(x, y, p)
                    board.place(x, y, p)
                    if won or board.is_full():
                        break
                if times:
                    rows.append([f"{size}x{size}", level, f"H{h}", round(sum(times) / len(times), 3),
                                 round(max(times), 3), round(sum(nodes) / len(nodes)), len(times)])
                print(f"  {size}x{size} {level} H{h} done", flush=True)

    print_table("Time per move vs board size", header, rows)
    save_csv("boards.csv", header, rows)

    plt = get_plt()
    if plt and rows:
        fig, ax = plt.subplots(figsize=(7, 4))
        for level in levels:
            for h in (1, 2):
                pts = [(r[0], r[3]) for r in rows if r[1] == level and r[2] == f"H{h}"]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=f"{level} (H{h})")
        ax.set_xlabel("board size")
        ax.set_ylabel("average time per move (s)")
        ax.set_title("Cost of a move vs board size (H1 vs H2)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "boards.png"), dpi=150)
        print("[saved] results/boards.png")



def main():
    ap = argparse.ArgumentParser(description="Gomoku AI experiments")
    ap.add_argument("experiment", choices=["pruning", "heuristics", "levels", "boards", "all"])
    ap.add_argument("--size", type=int, default=15, help="board size for pruning/levels/heuristics (default 15)")
    ap.add_argument("--games", type=int, default=10, help="games per pair")
    ap.add_argument("--positions", type=int, default=8, help="positions for the pruning experiment")
    ap.add_argument("--max-depth", type=int, default=4, help="deepest search in the pruning experiment")
    ap.add_argument("--candidates", type=int, default=8, help="candidate moves per node in the pruning experiment")
    ap.add_argument("--quick", action="store_true", help="tiny run to check that everything works")
    a = ap.parse_args()

    if a.quick:
        a.size, a.games, a.positions, a.max_depth = 9, 1, 3, 3
    sizes = [9, 13] if a.quick else [9, 13, 15, 19]
    board_plies = 6 if a.quick else 12

    if a.experiment in ("pruning", "all"):
        exp_pruning(a.size, a.positions, a.max_depth, a.candidates)
    if a.experiment in ("heuristics", "all"):
        exp_heuristics(a.size, a.games)
    if a.experiment in ("levels", "all"):
        exp_levels(a.size, a.games)
    if a.experiment in ("boards", "all"):
        exp_boards(sizes, ["Medium", "Hard"], board_plies)


if __name__ == "__main__":
    main()