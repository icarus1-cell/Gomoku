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

# depth = how many moves ahead (plies), candidates = how many moves to try per turn,
# pick_from = choose randomly among the top N moves (more = weaker, less predictable)
SETTINGS = {
    "Easy":   {"depth": 1, "candidates": 8,  "pick_from": 3},
    "Medium": {"depth": 2, "candidates": 10, "pick_from": 1},
    "Hard":   {"depth": 4, "candidates": 8,  "pick_from": 1},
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

    def minimax(self, board, depth, alpha, beta, maximizing):
        self.nodes += 1
        if depth == 0 or board.is_full():
            return evaluate(board, self.player)

        player = self.player if maximizing else self.opponent
        best = -math.inf if maximizing else math.inf

        for x, y in self.candidate_moves(board, self.candidates):
            if board.is_win(x, y, player):
                # Winning sooner (more depth left) is better; losing sooner is worse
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
        moves = self.candidate_moves(board)
        if not board.moves:
            return moves[0]

        # 1) Win right now if possible, 2) otherwise block the opponent's winning move
        for p in (self.player, self.opponent):
            for x, y in moves:
                if board.is_win(x, y, p):
                    return (x, y)

        # 3) Otherwise search
        scored = []
        alpha = -math.inf
        for x, y in moves[:self.candidates]:
            board.place(x, y, self.player)
            score = self.minimax(board, self.depth - 1, alpha, math.inf, False)
            board.undo()
            scored.append((score, (x, y)))
            alpha = max(alpha, score)

        scored.sort(reverse=True)
        return random.choice(scored[:self.pick_from])[1]