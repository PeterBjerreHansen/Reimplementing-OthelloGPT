import torch
import numpy as np

def tok_to_coord(i:int): 
    x = int(i % 8)
    y = int(np.floor(i / 8))
    return (x, y)

class AdditionConfig():

    def __init__(
        self,
        block_size: int,
        vocab_size: int,
        n_layer: int,
        n_head: int,
        n_embd: int,
        dropout: float,
        use_ln:bool,
        tie_embed:bool, 
        pad_tok = int
    ):
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.dropout = dropout
        self.use_ln = use_ln
        self.tie_embed = tie_embed
        self.pad_tok = pad_tok

    def to_dict(self) -> dict:
        return {
            "block_size": self.block_size,
            "vocab_size": self.vocab_size,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "n_embd": self.n_embd,
            "dropout": self.dropout, 
            "use_ln": self.use_ln,
            "tie_embed":self.tie_embed,
            "pad_tok":self.pad_tok
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AdditionConfig":
        return cls(
            block_size=d["block_size"],
            vocab_size=d["vocab_size"],
            n_layer=d["n_layer"],
            n_head=d["n_head"],
            n_embd=d["n_embd"],
            dropout=d["dropout"], 
            use_ln = d["use_ln"],
            tie_embed = d["tie_embed"],
            pad_tok = d["pad_tok"]
        )
    