import time
import tkinter as tk
from game import Board
from ai import AI

CANVAS = 600
MARGIN = 30
HEURISTIC_CHOICES = {
    "H0 (No Heuristic)": 0,
    "H1 (Line Patterns)": 1,
    "H2 (5-Cell Window)": 2,
}


class App:
    def __init__(self, root):
        self.root = root
        root.title("Gomoku")

        top = tk.Frame(root)
        top.pack(pady=5)
        self.difficulty = tk.StringVar(value="Medium")
        self.size = tk.IntVar(value=15)
        self.heuristic = tk.StringVar(value="H1 (Line Patterns)")
        self.pruning = tk.BooleanVar(value=True)
        tk.Label(top, text="Difficulty:").pack(side="left")
        tk.OptionMenu(top, self.difficulty, "Easy", "Medium", "Hard").pack(side="left")
        tk.Label(top, text="  Board size:").pack(side="left")
        tk.OptionMenu(top, self.size, 9, 13, 15, 19).pack(side="left")
        tk.Label(top, text="  Heuristic:").pack(side="left")
        tk.OptionMenu(top, self.heuristic, *HEURISTIC_CHOICES.keys()).pack(side="left")
        tk.Checkbutton(top, text="Alpha-Beta", variable=self.pruning).pack(side="left", padx=(10, 0))
        tk.Button(top, text="New Game", command=self.new_game).pack(side="left", padx=10)

        self.status = tk.Label(root, font=("Helvetica", 12))
        self.status.pack()
        self.canvas = tk.Canvas(root, width=CANVAS, height=CANVAS, bg="bisque")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_click)

        self.new_game()

    def new_game(self):
        n = self.size.get()
        h = HEURISTIC_CHOICES[self.heuristic.get()]
        self.board = Board(n)
        self.ai = AI(self.difficulty.get(), heuristic=h, use_pruning=self.pruning.get())
        self.cell = (CANVAS - 2 * MARGIN) / (n - 1)    # distance between grid lines
        self.game_over = False
        self.human_turn = True
        self.draw_board()
        self.status.config(text=f"Your turn (Black) | AI using H{h}, Alpha-Beta{self.ab_text()}")

    def ab_text(self):
        return "ON" if self.ai.use_pruning else "OFF"
    
    def pos(self, i):
        """Grid index -> pixel position."""
        return MARGIN + i * self.cell

    def draw_board(self):
        self.canvas.delete("all")
        n = self.board.size
        for i in range(n):
            self.canvas.create_line(self.pos(i), self.pos(0), self.pos(i), self.pos(n - 1))
            self.canvas.create_line(self.pos(0), self.pos(i), self.pos(n - 1), self.pos(i))

    def draw_stone(self, x, y, player):
        r = self.cell * 0.42
        cx, cy = self.pos(x), self.pos(y)
        color = "black" if player == 1 else "white"
        self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill=color, outline="black")
        # small red dot marks the most recent move
        self.canvas.delete("last")
        self.canvas.create_oval(cx - 3, cy - 3, cx + 3, cy + 3, fill="red", outline="", tags="last")

    def play(self, x, y, player):
        """Place a stone, draw it, check for the end. Returns True if the game continues."""
        won = self.board.is_win(x, y, player)   # check BEFORE placing (see line_info)
        self.board.place(x, y, player)
        self.draw_stone(x, y, player)
        if won:
            self.game_over = True
            self.status.config(text="You win!" if player == 1 else "AI wins!")
            return False
        if self.board.is_full():
            self.game_over = True
            self.status.config(text="Draw!")
            return False
        return True

    def on_click(self, event):
        if self.game_over or not self.human_turn:
            return
        x = round((event.x - MARGIN) / self.cell)
        y = round((event.y - MARGIN) / self.cell)
        if not self.board.in_board(x, y) or self.board.grid[x][y] != 0:
            return
        if self.play(x, y, 1):
            self.human_turn = False
            self.status.config(text="AI is thinking...")
            self.root.after(50, self.ai_turn)       # short delay so the label updates first

    def ai_turn(self):
        if self.game_over or self.human_turn:       # ignore leftovers from an old game
            return
        start = time.time()
        x, y = self.ai.find_best_move(self.board)
        elapsed = time.time() - start
        if self.play(x, y, 2):
            self.human_turn = True
            self.status.config(
                text=f"Your turn (H{self.ai.heuristic}, AB {self.ab_text()}: "f" {self.ai.nodes} nodes, {elapsed:.2f}s)"
            )


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()