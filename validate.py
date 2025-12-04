import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import matplotlib.pyplot as plt

from utils import *
from transformer import CausalTransformer

# ad hoc
RUN_NAME = "model_1"
MODEL_DIR = Path(f"models/{RUN_NAME}/")
device = "cpu"

# loading and init
run_dict = json.load(open(MODEL_DIR / "run_dict.json"))
config = AdditionConfig(**run_dict["config"])

if __name__ == "__main__":

    # ---- load data (fully, no memmap) ----
    VAL_TRACES_PATH = Path("othello/othello_data/val_traces.npy")
    VAL_LEGAL_PATH = Path("othello/othello_data/val_legal.npy")
    val_traces_np = np.load(VAL_TRACES_PATH) # traces: [N, L], uint8 (0..64)
    val_legal_np  = np.load(VAL_LEGAL_PATH) # legal: [N, MAX_MOVES, 64], uint8 {0,1}
    val_traces = torch.from_numpy(val_traces_np.astype(np.int64))
    val_legal  = torch.from_numpy(val_legal_np.astype(np.int64))
    N_val, L = val_traces.shape
    _, MAX_MOVES, VOCAB_SIZE = val_legal.shape  # (N, 60, 64)

    # how many time steps have at least one legal move
    legal_per_t = (val_legal.sum(dim=-1) > 0)
    moves_len = legal_per_t.sum(dim=1).tolist()

    # ---- load model ----
    model = CausalTransformer(config).to(device)
    state = torch.load(MODEL_DIR / "model.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()

    # ---- validation loop ----
    ps = []                 # prob mass on legal moves
    kls = []                # KL(uniform over legal || model dist)
    top_move_legality = []  # whether argmax is legal

    with torch.no_grad():
        for i in range(N_val):
            ps.append([])
            kls.append([])
            top_move_legality.append([])

            # one game as a batch of size 1
            batch = val_traces[i].unsqueeze(0).to(device)
            x_in = batch[:, :-1]
            logits = model(x_in)[0, 3:, :] 
            probs = F.softmax(logits, dim=-1).cpu().numpy()

            # how many actual move-steps we consider for this game
            T_game = min(moves_len[i], MAX_MOVES, probs.shape[0])

            for j in range(MAX_MOVES):
                if j < T_game:
                    # legal moves at time j: mask -> indices
                    legal_mask = val_legal_np[i, j]
                    posibilities = np.where(legal_mask == 1)[0]

                    Q = probs[j]
                    p_legal_moves = Q[posibilities]
                    top_move = Q.argmax()

                    # top-1 move legality
                    top_move_legality[-1].append(int(top_move in posibilities))

                    # summed prob mass on legal moves
                    ps[-1].append(p_legal_moves.sum())

                    # KL(uniform over legal || Q)
                    n_moves = len(posibilities)
                    if n_moves > 0:
                        P = np.zeros(VOCAB_SIZE + 1)  # 65 if you include PAD; keep simple
                        # here we assume model's vocab is 65 (64 squares + PAD),
                        # but legal moves are only over 0..63
                        P = np.zeros(VOCAB_SIZE + 1)
                        P[posibilities] = 1.0 / n_moves
                        # pad Q if needed to length 65
                        if Q.shape[0] == VOCAB_SIZE:
                            Q_ext = np.concatenate([Q, np.array([0.0])])
                        else:
                            Q_ext = Q
                        kl = np.sum(P * np.log((P + 1e-6) / (Q_ext + 1e-6)))
                    else:
                        kl = 0.0
                    kls[-1].append(kl)

                else:
                    # after game end: treat as trivially correct / full mass
                    ps[-1].append(1.0)
                    kls[-1].append(0.0)
                    top_move_legality[-1].append(1)

    ps_t = torch.tensor(ps)
    kls_t = torch.tensor(kls)
    top_t = torch.tensor(top_move_legality).float()

    print(f"Average prob mass on legal moves.  : {ps_t.mean().item():.4f}")
    print(f"Average KL(uniform legal || P)     : {kls_t.mean().item():.4f}")
    print(f"Average top move legality          : {top_t.mean().item():.4f}")

    # per-time curves
    T_plot = MAX_MOVES
    x = list(range(T_plot))
    plt.plot(x, ps_t.mean(dim=0)[:T_plot], label="P-mass on legal moves")
    plt.plot(x, kls_t.mean(dim=0)[:T_plot], label="KL(uniform legal || P)")
    plt.plot(x, top_t.mean(dim=0)[:T_plot], label="top move legality acc")
    plt.ylim(0, 1)
    plt.xlabel("round")
    plt.title(f"Performance over N={N_val} games.")
    plt.legend()
    plt.show()
