import numpy as np 
import matplotlib.pyplot as plt

# Constants
BLACK = 1
WHITE = -1
EMPTY = 0

def legal_moves_1d(arr:np.ndarray, player:int):
    n = len(arr)
    opp = -player
    legal = np.zeros(n, dtype=int)

    for i in range(n):
        if arr[i] != 0:
            continue

        # check left
        j = i - 1
        seen_opp = False
        while j >= 0 and arr[j] == opp:
            seen_opp = True
            j -= 1
        left_legal = seen_opp and j >= 0 and arr[j] == player

        # check right
        j = i + 1
        seen_opp = False
        while j < n and arr[j] == opp:
            seen_opp = True
            j += 1
        right_legal = seen_opp and j < n and arr[j] == player

        if left_legal or right_legal:
            legal[i] = 1

    return legal

def legal_moves(board:np.ndarray, player: int) -> np.ndarray:
    """
    Returns a 0/1 mask of legal moves along rows, columns, main diagonals,
    and anti-diagonals for the given player.
    """
    m, n = np.shape(board)

    # Rows
    row_mask = np.zeros_like(board, dtype=int)
    for r in range(m):
        row_mask[r, :] = legal_moves_1d(arr=board[r, :], player=player)

    # Columns
    col_mask = np.zeros_like(board, dtype=int)
    for c in range(n):
        col_mask[:, c] = legal_moves_1d(arr=board[:, c], player=player)

    # Diagonals (\)
    diag_mask = np.zeros_like(board, dtype=int)
    idx = np.arange(m * n).reshape(m, n)
    diag_mask_flat = diag_mask.ravel()
    for k in range(-m+1, n):
        line = board.diagonal(offset=k)
        dst = idx.diagonal(offset=k)
        diag_mask_flat[dst] = legal_moves_1d(arr=line, player=player)

    # Cross-diagonals (/)
    cross_mask = np.zeros_like(board, dtype=int)
    cross_mask_flat = cross_mask.ravel()
    idx_flipped = np.fliplr(idx)
    board_flipped = np.fliplr(board)
    for k in range(-(m - 1), n):
        line = board_flipped.diagonal(offset=k)
        dst = idx_flipped.diagonal(offset=k)
        cross_mask_flat[dst] = legal_moves_1d(arr=line, player=player)

    return np.maximum.reduce([row_mask, col_mask, diag_mask, cross_mask])

def hypothetical_move_1d(arr: np.ndarray, i: int, player: int) -> np.ndarray:

        n = arr.shape[0]
        new_arr = arr.copy()

        # scan left: find first non-opponent
        j = i - 1
        while j >= 0 and new_arr[j] == -player:
            j -= 1
        left_ok = (j >= 0 and new_arr[j] == player)
        left_start = j + 1  

        # scan right: find first non-opponent
        k = i + 1
        while k < n and new_arr[k] == -player:
            k += 1
        right_ok = (k < n and new_arr[k] == player)
        right_end = k 

        # place and flip using slices
        new_arr[i] = player
        if left_ok and left_start <= i - 1:
            new_arr[left_start:i] = player
        if right_ok and i + 1 <= right_end - 1:
            new_arr[i + 1:right_end] = player

        return new_arr

def hypothetical_move(
        board: np.ndarray, 
        move_coordinate:tuple, 
        player: int
        ) -> np.ndarray:
        """
        Applies the play_move_1d-method vertically, horizontionally, diagonally and across. 
        """
        board = board.copy()
        r, c = move_coordinate[0], move_coordinate[1]
        m, n = np.shape(board)

        # Horizontally 
        board[r, :] = hypothetical_move_1d(arr=board[r, :], i=c, player=player)

        # Vertically
        board[:, c] = hypothetical_move_1d(arr=board[:, c], i=r, player=player)

        # Diagonally [\]:
        offset = c - r
        if offset >= 0:
            # diag starts at (0, k)
            length = n - offset
            rows = np.arange(length)
            cols = rows + offset
            i_diag = r  # index in the diagonal array
        else:
            # diag starts at (-k, 0)
            length = n + offset
            rows = np.arange(length) - offset
            cols = np.arange(length)
            i_diag = c
        line = board[rows, cols]
        board[rows, cols] = hypothetical_move_1d(line, i=i_diag, player=player)

        # Across [/]:
        s = r + c
        r0 = max(0, s - (n - 1))
        r1 = min(n - 1, s)
        rows_ad = np.arange(r0, r1 + 1)
        cols_ad = s - rows_ad
        i_ad = r - r0  # index of (r,c) within that anti-diagonal
        line_ad = board[rows_ad, cols_ad]
        board[rows_ad, cols_ad] = hypothetical_move_1d(line_ad, i=i_ad, player=player)
        
        return board

class Othello_state():

    def __init__(self, board_size = 8):
        board = np.zeros((board_size, board_size), dtype=np.int8)
        board[3, 4] = BLACK; board[3, 3] = WHITE
        board[4, 3] = BLACK; board[4, 4] = WHITE
        self.board_size = board_size
        self.initial_board = board.copy()
        self.board = board.copy()

    # Updating the board 
    def current_legal_moves(self, player:int):
        return legal_moves(self.board, player)

    def play_move(self, move_coordinate, player):
        self.board = hypothetical_move(
            board=self.board, 
            move_coordinate= move_coordinate, 
            player=player
        )
        return None

    # ---------- Plotting etc. ----------
    def display_state(self, show_legal_for=None, ax=None, title=None):
        """
        Plotting the Othelloboard. If show_legal_for is BLACK/WHITE, 
        then place 'x' on the legal squares.
        """
        n = self.board_size
        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 7))
        else:
            fig = ax.figure
            ax.clear()

        # Board frame (top-left origin)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(n - 0.5, -0.5)  # invert Y so row 0 is at top
        ax.set_aspect("equal", adjustable="box")
        ax.set_facecolor("#2e7d32")  # green

        # Grid
        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color="black", linewidth=1.2)

        # Axis labels
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels([chr(ord('A') + i) for i in range(n)])
        ax.set_yticklabels([str(i + 1) for i in range(n)])

        # Stones
        black_rc = np.argwhere(self.board == 1)
        white_rc = np.argwhere(self.board == -1)
        if len(black_rc):
            ax.scatter(black_rc[:,1], black_rc[:,0], s=600, c="black")
        if len(white_rc):
            ax.scatter(white_rc[:,1], white_rc[:,0], s=600,
                    facecolors="white", edgecolors="black", linewidths=1.2)

        # Legal markers
        if show_legal_for is not None:
            legal = self.current_legal_moves(show_legal_for)
            pts = np.argwhere(legal)
            if len(pts):
                color = "black" if show_legal_for == 1 else "white"
                ax.scatter(pts[:,1], pts[:,0], s=180, marker="x",
                        c=color, linewidths=2.0)

        # Title / score
        b = int(np.sum(self.board == 1))
        w = int(np.sum(self.board == -1))
        if title is None:
            who = "BLACK (●)" if show_legal_for == 1 else ("WHITE (○)" if show_legal_for == -1 else "")
            title = f"{who} — Score ● {b}  ○ {w}" if who else f"Score ● {b}  ○ {w}"
        ax.set_title(title)

        fig.canvas.draw_idle()
        return fig, ax

    def save_state(self, path: str, *, ax=None, fig=None, dpi: int = 200,
                transparent: bool = False, tight: bool = True):
        """
        Save the already-rendered board without redrawing.
        Pass either ax or fig from your display_state call.
        """
        if fig is None and ax is None:
            raise ValueError("Pass fig or ax to save the current board without redrawing.")
        if fig is None:
            fig = ax.figure

        fig.canvas.draw()  # ensure it's up-to-date
        kwargs = {"dpi": dpi, "transparent": transparent}
        if tight:
            kwargs["bbox_inches"] = "tight"
        fig.savefig(path, **kwargs)
        return None

if __name__ == "__main__":
    othello_board = Othello_state()
    print(othello_board.board)