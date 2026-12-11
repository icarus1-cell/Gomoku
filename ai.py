import math
import random
from game import DIRECTIONS

WIN = 1_000_000

# (stones in a row, open ends) -> score. A line with 0 open ends is dead, so it scores 0.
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




def pattern_score(count, open_ends):
    if count >= 5:
        return 100000
    return PATTERN_SCORES.get((count, open_ends), 0)


def evaluate(board, ai_player):
    """Heuristic: (AI's line scores) minus (opponent's line scores)."""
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


def point_score(board, x, y):
    """How valuable is the empty cell (x, y) for EITHER player? Used to sort moves."""
    total = 0
    for p in (1, 2):
        for dx, dy in DIRECTIONS:
            count, open_ends = board.line_info(x, y, dx, dy, p)
            total += pattern_score(count, open_ends)
    return total


class AI:
    def __init__(self, difficulty, player=2, use_pruning=True):
        s = SETTINGS[difficulty]
        self.depth = s["depth"]
        self.candidates = s["candidates"]
        self.pick_from = s["pick_from"]
        self.player = player
        self.opponent = 3 - player
        self.use_pruning = use_pruning
        self.nodes = 0
        self.last_score = None

    def candidate_moves(self, board, limit=None):
        """Empty cells within 2 steps of a stone, best-looking first."""
        if not board.moves:
            return [(board.size // 2, board.size // 2)]
        cells = set()
        for x, y in board.moves:
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    nx, ny = x + dx, y + dy
                    if board.in_board(nx, ny) and board.grid[nx][ny] == 0:
                        cells.add((nx, ny))
        ordered = sorted(cells, key=lambda c: point_score(board, c[0], c[1]), reverse=True)
        return ordered[:limit]