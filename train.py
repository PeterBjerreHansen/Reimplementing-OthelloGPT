# train_memmap.py
import json, math, time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, RandomSampler

from utils import *
from transformer import CausalTransformer, build_GPT_optimizer

# Model hyperparameters
block_size = 64 
n_embd = 512
n_head = 8
n_layer = 8

# Training hyperparameters
learning_rate = 3e-4
batch_size = 512
device = "mps" if torch.backends.mps.is_available() else "cpu" 
total_iters = 60_000
log_every = 100
weight_decay = 0.1
warmup_steps = int(0.1 * total_iters) # 10% warmup for LambdaLR scheduler

# Data / run config
RUN_NAME = "trace_pred_v1"
LOAD_MODEL = False
LOAD_NAME = "trace_pred_v1"
MODEL_DIR = Path(f"models/{RUN_NAME}/")
LOAD_DIR = Path(f"models/{LOAD_NAME}/")
SEED = 1337
NPMEM_PATH = Path("othello/othello_data/state_pred_train_traces.npy")

# Tokens 
PAD = 64 # padding token id
VOCAB_SIZE = 65 # 64 squares + 1 pad
PREFIX = [28, 27, 35, 36] # the 4-token prefix for each game
L = 64 # final fixed sequence-length

# DataLoader settings
NUM_WORKERS = 2
PERSISTENT_WORKERS = True
PREFETCH_FACTOR = 2
PIN_MEMORY = device == "cuda"

# ---------- Model config ----------
config = AdditionConfig(
    block_size=block_size,
    vocab_size=VOCAB_SIZE,
    n_layer=n_layer,
    n_head=n_head,
    n_embd=n_embd,
    dropout=0.0,
    use_ln=True,
    tie_embed=False,
    pad_tok=PAD,
)

# ---------- Dataset using memmap ----------
class OthelloMemmap(Dataset):
    """
    Map-style dataset backed by .npy memmap (uint8, shape [N, L]).
    Returns (input, target) where:
      input  = seq[:-1]  (length L-1)
      target = seq[1:]   (length L-1)
    """
    def __init__(self, npy_path: Path):
        self.arr = np.load(npy_path, mmap_mode="r")
        print(f"Training on {len(self.arr)} games.")
        assert self.arr.dtype == np.uint8 and self.arr.ndim == 2 and self.arr.shape[1] == L, \
            f"Expected uint8 memmap of shape [N,{L}] at {npy_path}, got {self.arr.dtype} {self.arr.shape}"

    def __len__(self):
        return self.arr.shape[0]

    def __getitem__(self, idx):
        x = self.arr[idx]
        x = torch.from_numpy(x.astype(np.int64)) 
        inp = x[:-1]  
        tgt = x[1:]     
        return inp, tgt

def collate_batch(batch):
    # Fixed length -> simple stack
    inp = torch.stack([b[0] for b in batch], dim=0)  # [B, L-1]
    tgt = torch.stack([b[1] for b in batch], dim=0)  # [B, L-1]
    return inp, tgt

# ---------- Training ----------
def lr_lambda(step):
    if step < warmup_steps:
        return float(step) / max(1, warmup_steps)

    # progress from 0 to 1 after warmup
    progress = float(step - warmup_steps) / max(1, total_iters - warmup_steps)
    progress = min(1.0, max(0.0, progress))

    # cosine decay 1 -> 0
    return 0.5 * (1.0 + math.cos(math.pi * progress))

if __name__ == "__main__":
    torch.manual_seed(SEED)

    # Dataset / DataLoader
    dataset = OthelloMemmap(NPMEM_PATH)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=RandomSampler(dataset),  # random access
        num_workers=NUM_WORKERS,
        persistent_workers=PERSISTENT_WORKERS,
        prefetch_factor=PREFETCH_FACTOR,
        pin_memory=PIN_MEMORY,
        collate_fn=collate_batch,
        drop_last=True
    )

    # Model / Optimizer / Scheduler
    model = CausalTransformer(config).to(device)
    optimizer = build_GPT_optimizer(model, lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # (Optional) load weights
    if LOAD_MODEL:
        ckpt_path = LOAD_DIR / "model.pt"
        if ckpt_path.exists():
            state = torch.load(ckpt_path, map_location="cpu")
            model.load_state_dict(state)
            print(f"[load] Loaded model weights from {ckpt_path}")
        else:
            print(f"[load] WARNING: {ckpt_path} not found; training from scratch.")

    # Training loop
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    running = []

    # Make an endless iterator over the loader
    loader_iter = iter(loader)
    start_time = time.time()
    ema_loss = None
    prev_window_mean = None

    for it in range(1, total_iters + 1):
        try:
            inp, tgt = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            inp, tgt = next(loader_iter)

        if device != "cpu":
            inp = inp.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)

        # Forward
        logits = model(inp)  # [B, L-1, V]

        # Loss (ignore padding id directly)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            tgt.view(-1),
            ignore_index=PAD
        )
        loss_val = loss.item()

        # Step
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Book keeping
        running.append(loss_val)

        # ---- logging with throughput & smoothed loss ----
        if ema_loss is None:
            ema_loss = loss_val
        else:
            ema_loss = 0.9 * ema_loss + 0.1 * loss_val

        if it % log_every == 0:
            window = running[-log_every:]
            window_mean = sum(window) / len(window)

            # change in window-avg loss since last log
            if prev_window_mean is None:
                delta = 0.0
            else:
                delta = window_mean - prev_window_mean
            prev_window_mean = window_mean

            # throughput
            elapsed = time.time() - start_time
            seen_batches = it
            seen_samples = seen_batches * batch_size   # approx, drop_last=True
            tokens_per_sample = L
            tokens_processed = seen_samples * tokens_per_sample

            samples_per_sec = seen_samples / elapsed
            tokens_per_sec = tokens_processed / elapsed

            print(
                f"iter {it:6d} "
                f"| loss {window_mean:.4f} "
                f"| ema {ema_loss:.4f} "
                f"| d_loss {delta:+.4f} "
                f"| samples/s {samples_per_sec:7.1f} "
                f"| tok/s {tokens_per_sec:8.1f}"
            )

    # Save
    print("\n[save] Saving model...\n")
    torch.save(model.state_dict(), MODEL_DIR / "model.pt")

    run_dict = {
        "seed": SEED,
        "lr": learning_rate,
        "batch_size": batch_size,
        "total_iters": total_iters,
        "config": config.to_dict(),
        "task": "trace_prediction",
    }
    with open(MODEL_DIR / "run_dict.json", "w") as fp:
        json.dump(run_dict, fp, indent=2)
    print(f"[done] Saved to {MODEL_DIR}")
