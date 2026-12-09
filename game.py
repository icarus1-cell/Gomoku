# Directions to check for a line: right, down, diagonal down-right, diagonal up-right
DIRECTIONS = [(1, 0), (0, 1), (1, 1), (1, -1)]


class Board:
    def __init__(self, size, exact_five=False):
        self.size = size
        self.grid = [[0] * size for _ in range(size)]   # 0 = empty, 1 = Black, 2 = White
        self.moves = []                                  # every move in order, as (x, y)
        self.exact_five = exact_five                     # True = overline (6+) does not win

    def in_board(self, x, y):
        return 0 <= x < self.size and 0 <= y < self.size

    def place(self, x, y, player):
        self.grid[x][y] = player
        self.moves.append((x, y))

    def undo(self):
        x, y = self.moves.pop()
        self.grid[x][y] = 0

    def is_full(self):
        return len(self.moves) == self.size * self.size

    def line_info(self, x, y, dx, dy, player):
        """Count the stones of `player` in a line through (x, y), counting (x, y) itself.
        Also count how many ends of that line are open (empty).
        Note: it never reads the cell (x, y), so we can ask "what if player played here?"
        without actually placing a stone."""
        count = 1
        open_ends = 0
        for sign in (1, -1):                             # walk one way, then the other
            nx, ny = x + sign * dx, y + sign * dy
            while self.in_board(nx, ny) and self.grid[nx][ny] == player:
                count += 1
                nx += sign * dx
                ny += sign * dy
            if self.in_board(nx, ny) and self.grid[nx][ny] == 0:
                open_ends += 1
        return count, open_ends

    def is_win(self, x, y, player):
        """Would a stone of `player` at (x, y) complete five in a row?"""
        for dx, dy in DIRECTIONS:
            count, _ = self.line_info(x, y, dx, dy, player)
            if count == 5 or (count > 5 and not self.exact_five):
                return True
        return False