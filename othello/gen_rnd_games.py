#!/usr/bin/env python
from pathlib import Path
from typing import List, Dict, Any, Iterable
import json
import numpy as np
from othello import *  # Othello_state, BLACK, etc.

# ---- constants / tokens -----------------------------------------------------
PAD_MOVE = 64           # padding token for moves
SEQ_LEN = 64            # length of move sequence fed to model
PREFIX = [28, 27, 35, 36]

PAD_BOARD = -2          # padding value for boards (board values are typically -1,0,1)
PAD_PLAYER = 0          # padding value for players (players are typically -1,+1)
BOARD_LEN = 8           # 8x8 Othello
MAX_MOVES = 60          # at most 60 stones can be placed over a game
N_MOVES = 64            # 64 board squares

# ---- random game generation -------------------------------------------------

def random_game_trace64(
    othello_state,
    *,
    seed: int | None = None,
    reset: bool = True,
) -> Dict[str, Any]:
    """
    Generate a random-vs-random game trace as 0..63 indices (row-major).
    Uniformly samples a legal move each turn; passes when no legal move exists.
    Stops when neither player can move.

    Returns a dict with keys:
        - "trace": list[int]               (played moves as 0..63)
        - "players": list[int]             (player to move at each step, ±1)
        - "legal_moves": list[list[int]]
        - "boards": list[list[list[int]]]  (board state BEFORE each move)
    """
    rng = np.random.default_rng(seed)

    if reset:
        othello_state.board = othello_state.initial_board.copy()

    trace: List[int] = []
    players: List[int] = []
    legal_moves: List[List[int]] = []
    boards: List[List[List[int]]] = []

    player = BLACK
    while True:
        legal_self = othello_state.current_legal_moves(player)
        legal_opp = othello_state.current_legal_moves(-player)

        if not legal_self.any() and not legal_opp.any():
            break

        if not legal_self.any():
            player = -player
            continue

        coords = np.argwhere(legal_self)
        players.append(player)
        legal_moves.append(
            [int(r) * othello_state.board_size + int(c) for r, c in coords]
        )
        boards.append(othello_state.board.tolist())

        r, c = coords[rng.integers(len(coords))]
        r, c = int(r), int(c)
        othello_state.play_move((r, c), player)
        trace.append(r * othello_state.board_size + c)

        player = -player

    return {
        "trace": trace,
        "players": players,
        "legal_moves": legal_moves,
        "boards": boards,
    }

def generate_traces64(n: int, seed: int | None = None) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    records: List[Dict[str, Any]] = []
    for _ in range(n):
        beginning_state = Othello_state()
        sub_seed = int(rng.integers(0, 2**63 - 1))
        records.append(random_game_trace64(beginning_state, seed=sub_seed, reset=True))
    return records

# ---- saving -----------------------------------------------------------------

def save_jsonl(
    records: Iterable[Dict[str, Any]],
    path: str | Path,
    *,
    include_trace: bool = True,
    include_boards: bool = True,
    include_players: bool = True,
    include_legal_moves: bool = True,
    append: bool = False,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append and path.exists() else "w"
    with path.open(mode, encoding="utf-8") as f:
        for rec in records:
            out: Dict[str, Any] = {}
            if include_trace:
                out["trace"] = rec["trace"]
            if include_boards:
                out["boards"] = rec["boards"]
            if include_players:
                out["players"] = rec["players"]
            if include_legal_moves:
                out["legal_moves"] = rec["legal_moves"]
            json.dump(out, f)
            f.write("\n")

def save_npy_chunk(
    records: List[Dict[str, Any]],
    out_prefix: Path,
    *,
    offset: int,          # starting row index in the big arrays
    total_size: int,      # total number of games in the full dataset
    save_traces: bool = True,
    save_boards: bool = True,
    save_players: bool = True,
    save_legal: bool = False,
    seq_len: int = SEQ_LEN,
    pad_move: int = PAD_MOVE,
    use_prefix_tokens: bool = True,
) -> None:
    """
    Append one chunk of records into (possibly existing) .npy files using memmaps.

    Files (if enabled):
        <out_prefix>_traces.npy   shape (total_size, seq_len)
        <out_prefix>_boards.npy   shape (total_size, MAX_MOVES, 8, 8)
        <out_prefix>_players.npy  shape (total_size, MAX_MOVES)
        <out_prefix>_legal.npy    shape (total_size, MAX_MOVES, 64)  (0/1 mask of legal moves)
    """
    N_chunk = len(records)
    if N_chunk == 0:
        return

    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # ----- traces -----
    if save_traces:
        traces_path = out_prefix.with_name(out_prefix.name + "_traces.npy")
        mode = "r+" if traces_path.exists() else "w+"
        mm_traces = np.lib.format.open_memmap(
            traces_path,
            mode=mode,
            dtype=np.uint8,
            shape=(total_size, seq_len),
        )

        for i, rec in enumerate(records):
            base_trace: List[int] = rec["trace"]
            t = list(base_trace)
            if use_prefix_tokens:
                t = list(PREFIX) + t
            t = t[:seq_len]
            if len(t) < seq_len:
                t += [pad_move] * (seq_len - len(t))
            mm_traces[offset + i] = np.asarray(t, dtype=np.uint8)

        del mm_traces  # flush

    # ----- boards / players / legal moves -----
    if save_boards or save_players or save_legal:
        T = MAX_MOVES

        if save_boards:
            boards_path = out_prefix.with_name(out_prefix.name + "_boards.npy")
            mode = "r+" if boards_path.exists() else "w+"
            mm_boards = np.lib.format.open_memmap(
                boards_path,
                mode=mode,
                dtype=np.int8,
                shape=(total_size, T, BOARD_LEN, BOARD_LEN),
            )

        if save_players:
            players_path = out_prefix.with_name(out_prefix.name + "_players.npy")
            mode = "r+" if players_path.exists() else "w+"
            mm_players = np.lib.format.open_memmap(
                players_path,
                mode=mode,
                dtype=np.int8,
                shape=(total_size, T),
            )

        if save_legal:
            legal_path = out_prefix.with_name(out_prefix.name + "_legal.npy")
            mode = "r+" if legal_path.exists() else "w+"
            mm_legal = np.lib.format.open_memmap(
                legal_path,
                mode=mode,
                dtype=np.uint8,  # 0/1 mask over 64 moves
                shape=(total_size, T, N_MOVES),
            )

        for i, rec in enumerate(records):
            Ti = min(len(rec["boards"]), T)

            if save_boards:
                b = np.asarray(rec["boards"][:Ti], dtype=np.int8)  # (Ti, 8, 8)
                mm_boards[offset + i, :, :, :] = PAD_BOARD
                mm_boards[offset + i, :Ti] = b

            if save_players:
                p = np.asarray(rec["players"][:Ti], dtype=np.int8)  # (Ti,)
                mm_players[offset + i, :] = PAD_PLAYER
                mm_players[offset + i, :Ti] = p

            if save_legal:
                # initialize all zeros
                mm_legal[offset + i, :, :] = 0
                for t_idx in range(min(len(rec["legal_moves"]), T)):
                    legals_t = rec["legal_moves"][t_idx]  # list of move indices 0..63
                    vec = np.zeros(N_MOVES, dtype=np.uint8)
                    vec[legals_t] = 1
                    mm_legal[offset + i, t_idx, :] = vec

        if save_boards:
            del mm_boards
        if save_players:
            del mm_players
        if save_legal:
            del mm_legal

# ---- main -------------------------------------------------------------------
if __name__ == "__main__":

    # what to save 
    SAVE_AS_NPY = True

    # where to save
    OUT_DIR = Path("othello_data")
    FILE_NAME = "val_data"
    file_prefix = OUT_DIR / FILE_NAME

    # what to save (only npy) 
    N_GAMES = 1_000
    SAVE_BOARDS = False 
    SAVE_PLAYERS = False  
    SAVE_LEGAL = True
    
    installment_size = 1000
    assert N_GAMES % installment_size == 0
    installments = int(N_GAMES / installment_size)

    offset = 0
    for i in range(installments):

        print(f"\nInstallment {i+1} / {installments}, size={installment_size}.")

        # generate games
        records = generate_traces64(n=installment_size)

        # saving
        if SAVE_AS_NPY:
            save_npy_chunk(
                records,
                file_prefix,
                offset=offset,
                total_size=N_GAMES,
                save_traces=True,
                save_boards=SAVE_BOARDS,
                save_players=SAVE_PLAYERS,
                save_legal=SAVE_LEGAL,
            )
            offset += installment_size

        else: 
            jsonl_path = file_prefix.with_suffix(".jsonl")
            save_jsonl(
                records,
                jsonl_path,
                include_trace=True,
                include_boards=True,
                include_players=True,
                include_legal_moves=True,
                append=True,
            )
