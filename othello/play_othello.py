import matplotlib.pyplot as plt
from othello import *

def play_othello():
    """Play a game of Othello"""
    othello_state = Othello_state()
    next_player = BLACK

    fig, ax = plt.subplots(figsize=(7, 7))
    while plt.fignum_exists(fig.number):

        # end/pass 
        lm_self = othello_state.current_legal_moves(next_player)
        lm_opp  = othello_state.current_legal_moves(-next_player)
        if not lm_self.any() and not lm_opp.any():
            # game over
            othello_state.display_state(show_legal_for=None, ax=ax)
            break

        if not lm_self.any():
            next_player = -next_player
            continue

        # state and legal moves displayed
        othello_state.display_state(show_legal_for=next_player, ax=ax)

        # wait for one click (close window to quit)
        pts = plt.ginput(1, timeout=-1)
        if not pts:
            break
        x, y = pts[0]
        r, c = int(round(y)), int(round(x))
        if 0 <= r < othello_state.board_size and 0 <= c < othello_state.board_size and lm_self[r, c]:
            othello_state.play_move((r, c), next_player)
            next_player = -next_player 

    plt.close(fig)

if __name__ == "__main__":
    play_othello()