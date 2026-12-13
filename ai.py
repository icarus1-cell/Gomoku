import math
import random
from game import DIRECTIONS

WIN = 1_000_000

# Heuristic 1: contiguous line-pattern scores -> score.
# A line with 0 open ends is dead, so it scores 0.
PATTERN_SCORES = {
    (4, 2): 10000,   # open four: can't be stopped
    (4, 1): 1000,    # closed four: must be blocked now
    (3, 2): 1000,    # open three: becomes an open four next move
    (3, 1): 100,
    (2, 2): 100,
    (2, 1): 10,
    (1, 2): 10,
    (1, 1): 1,
}

# Heuristic 2: 5-cell sliding window threat scores (handles gapped threats like X X . X,
# ignores blocked windows containing both players, and applies defensive weighting).
WINDOW_AI_SCORES = {1: 2, 2: 25, 3: 400, 4: 6000, 5: 100000}
WINDOW_OPP_SCORES = {1: 3, 2: 35, 3: 600, 4: 10000, 5: 100000}
_WINDOWS_CACHE = {}

# depth = how many moves ahead (plies), candidates = how many moves to try per turn,
# pick_from = choose randomly among the top N moves (more = weaker, less predictable)
SETTINGS = {
    "Easy":   {"depth": 1, "candidates": 8,  "pick_from": 3},
    "Medium": {"depth": 2, "candidates": 10, "pick_from": 1},
    "Hard":   {"depth": 4, "candidates": 8,  "pick_from": 1},
}


def evaluate_h0(board, ai_player):
    """Heuristic 0 (baseline, no evaluation): every unfinished position scores 0, so the search
    only sees wins and losses that happen inside its depth limit."""
    return 0


def pattern_score(count, open_ends):
    if count >= 5:
        return 100000
    return PATTERN_SCORES.get((count, open_ends), 0)


def evaluate_h1(board, ai_player):
    """Heuristic 1: contiguous line-pattern evaluation. Scores each stone in each direction"""
    score = 0
    for x, y in board.moves:
        p = board.grid[x][y]
        for dx, dy in DIRECTIONS:
            # Only score a line from its first stone, so it isn't counted many times
            px, py = x - dx, y - dy
            if board.in_board(px, py) and board.grid[px][py] == p:
                continue
            count, open_ends = board.line_info(x, y, dx, dy, p)
            s = pattern_score(count, open_ends)
            score += s if p == ai_player else -s
    return score


# Backward-compatible alias
evaluate = evaluate_h1


def _get_windows(size):
    """Precompute all valid 5-cell windows on a size x size board."""
    windows = _WINDOWS_CACHE.get(size)
    if windows is not None:
        return windows
    windows = []
    for x in range(size):
        for y in range(size):
            for dx, dy in DIRECTIONS:
                ex, ey = x + 4 * dx, y + 4 * dy
                if 0 <= ex < size and 0 <= ey < size:
                    windows.append((
                        x, y,
                        x + dx, y + dy,
                        x + 2 * dx, y + 2 * dy,
                        x + 3 * dx, y + 3 * dy,
                        ex, ey,
                    ))
    _WINDOWS_CACHE[size] = windows
    return windows


def evaluate_h2(board, ai_player):
    """Heuristic 2: 5-cell sliding window evaluation with defensive bias & centrality.
    Detects gapped threats, skips blocked windows, and naturally
    rewards central intersections that participate in more 5-cell windows."""
    opp = 3 - ai_player
    grid = board.grid
    score = 0
    for x0, y0, x1, y1, x2, y2, x3, y3, x4, y4 in _get_windows(board.size):
        c0 = grid[x0][y0]
        c1 = grid[x1][y1]
        c2 = grid[x2][y2]
        c3 = grid[x3][y3]
        c4 = grid[x4][y4]
        if not (c0 or c1 or c2 or c3 or c4):
            continue
        ai_c = (c0 == ai_player) + (c1 == ai_player) + (c2 == ai_player) + (c3 == ai_player) + (c4 == ai_player)
        opp_c = (c0 == opp) + (c1 == opp) + (c2 == opp) + (c3 == opp) + (c4 == opp)
        if ai_c and opp_c:
            continue
        if ai_c:
            score += WINDOW_AI_SCORES[ai_c]
        else:
            score -= WINDOW_OPP_SCORES[opp_c]
    return score


HEURISTICS = {
    0: evaluate_h0,
    1: evaluate_h1,
    2: evaluate_h2,
}


def h1_move_score(board, x, y):
    """Move ordering for H1: the H1 patterns that either player would make at (x, y)."""
    total = 0
    for p in (1, 2):
        for dx, dy in DIRECTIONS:
            count, open_ends = board.line_info(x, y, dx, dy, p)
            total += pattern_score(count, open_ends)
    return total


def h2_move_delta(board, x, y, player, ai_player):
    """How much evaluate_h2 changes if `player` plays at (x, y).
    Only the windows that contain (x, y) can change, so there is no need to rescan the board."""
    def value(mine, theirs):
        if mine and theirs:
            return 0
        if mine:
            return WINDOW_AI_SCORES[mine]
        if theirs:
            return -WINDOW_OPP_SCORES[theirs]
        return 0

    grid = board.grid
    delta = 0
    for dx, dy in DIRECTIONS:
        for offset in range(5):                  # position of (x, y) inside the window
            sx, sy = x - offset * dx, y - offset * dy
            if not (board.in_board(sx, sy) and board.in_board(sx + 4 * dx, sy + 4 * dy)):
                continue
            cells = [grid[sx + i * dx][sy + i * dy] for i in range(5)]
            mine = cells.count(ai_player)
            theirs = cells.count(3 - ai_player)
            before = value(mine, theirs)
            if player == ai_player:
                after = value(mine + 1, theirs)
            else:
                after = value(mine, theirs + 1)
            delta += after - before
    return delta


class AI:
    def __init__(self, difficulty, player=2, use_pruning=True, heuristic=1):
        if heuristic not in HEURISTICS:
            raise ValueError(f"Unknown heuristic: {heuristic}")
        s = SETTINGS[difficulty]
        self.depth = s["depth"]
        self.candidates = s["candidates"]
        self.pick_from = s["pick_from"]
        self.player = player
        self.opponent = 3 - player
        self.use_pruning = use_pruning
        self.heuristic = heuristic
        self.evaluate_fn = HEURISTICS[heuristic]
        self.nodes = 0
        self.last_score = None
        # H0 searches every candidate, so depth 4 is too slow without pruning
        if heuristic == 0:
            self.depth = min(self.depth, 3)

    def candidate_moves(self, board, limit=None, player=None, maximizing=None):
        """Empty cells within 2 steps of a stone, best-looking first."""
        if not board.moves:
            return [(board.size // 2, board.size // 2)]
        if player is None:
            player = self.player
        cells = set()
        for x, y in board.moves:
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    nx, ny = x + dx, y + dy
                    if board.in_board(nx, ny) and board.grid[nx][ny] == 0:
                        cells.add((nx, ny))
        # H0: pure Minimax. No ordering by value and no candidate limit
        # (sorted only so that results are reproducible).
        if self.heuristic == 0:
            c = board.size // 2
            return sorted(cells, key=lambda m: (max(abs(m[0] - c), abs(m[1] - c)),
                                        abs(m[0] - c) + abs(m[1] - c),
                                        m))

        # H2: same order as evaluating the whole board, but only the changed windows
        if self.heuristic == 2:
            ordered = sorted(cells, key=lambda c: h2_move_delta(board, c[0], c[1], player, self.player),
                             reverse=maximizing)
        # H1: uses only H1's own pattern values
        else:
            ordered = sorted(cells, key=lambda c: h1_move_score(board, c[0], c[1]), reverse=True)
        return ordered[:limit]

    def minimax(self, board, depth, alpha, beta, maximizing):
        self.nodes += 1
        if board.is_full():
            return 0                                  # draw
        if depth == 0:
            return self.evaluate_fn(board, self.player)

        player = self.player if maximizing else self.opponent
        best = -math.inf if maximizing else math.inf

        for x, y in self.candidate_moves(board, self.candidates, player, maximizing):
            if board.is_win(x, y, player):
                # Winning sooner is better; losing sooner is worse
                score = WIN + depth if maximizing else -(WIN + depth)
            else:
                board.place(x, y, player)
                score = self.minimax(board, depth - 1, alpha, beta, not maximizing)
                board.undo()

            if maximizing:
                best = max(best, score)
                alpha = max(alpha, best)
            else:
                best = min(best, score)
                beta = min(beta, best)
            if self.use_pruning and beta <= alpha:  # alpha-beta cutoff
                break
        return best

    def find_best_move(self, board):
        self.nodes = 0
        self.last_score = None
        moves = self.candidate_moves(board, player=self.player, maximizing=True)
        if not board.moves:
            return moves[0]

        # 1) Win right now if possible, 2) otherwise block the opponent's winning move
        #    (not for H0: pure Minimax must find these by searching)
        shortcut_players = () if self.heuristic == 0 else (self.player, self.opponent)
        for p in shortcut_players:
            for x, y in moves:
                if board.is_win(x, y, p):
                    return (x, y)

        # 3) Otherwise search
        scored = []
        alpha = -math.inf
        limit = None if self.heuristic == 0 else self.candidates
        for x, y in moves[:limit]:
            if board.is_win(x, y, self.player):
                score = WIN + self.depth
            else:
                board.place(x, y, self.player)
                score = self.minimax(board, self.depth - 1, alpha, math.inf, False)
                board.undo()
            scored.append((score, (x, y)))
            if self.use_pruning:
                alpha = max(alpha, score)

        # Sort by score only, so ties keep the search order. With Alpha-Beta a later
        # move with an equal score may only be a bound, so it must not jump ahead.
        scored.sort(key=lambda item: item[0], reverse=True)
        self.last_score = scored[0][0]
        return random.choice(scored[:self.pick_from])[1]