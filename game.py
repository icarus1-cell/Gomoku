# Directions
DIRECTIONS = [(1, 0), (0, 1), (1, 1), (1, -1)]


class Board:
    def __init__(self, size, exact_five=False):
        self.size = size
        self.grid = [[0] * size for _ in range(size)]   
        self.moves = []                                 
        self.exact_five = exact_five                     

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
        count = 1
        open_ends = 0
        for sign in (1, -1):                             
            nx, ny = x + sign * dx, y + sign * dy
            while self.in_board(nx, ny) and self.grid[nx][ny] == player:
                count += 1
                nx += sign * dx
                ny += sign * dy
            if self.in_board(nx, ny) and self.grid[nx][ny] == 0:
                open_ends += 1
        return count, open_ends

    def is_win(self, x, y, player):
        for dx, dy in DIRECTIONS:
            count, _ = self.line_info(x, y, dx, dy, player)
            if count == 5 or (count > 5 and not self.exact_five):
                return True
        return False