"""Causal (decoder-only) Transformer next-event model.

Per step the input is the same as the GRU's: an event embedding, small embeddings of the other
categoricals and the numeric inputs, mixed by a linear layer, plus a learned embedding of the step's
position inside the window. With the full-history window (>= the longest sequence) that position is
the event's absolute index, which is allowed (DECISIONS #16). Pre-LayerNorm blocks with causal
self-attention: step t attends only to steps <= t, so, as with the GRU, one pass over a sequence
predicts every position. Time enters through the log-gap input. `positions=False` drops the position
embedding (ablation): order then comes only from the causal mask and the log-gap inputs.

Attention uses PyTorch's plain ("math") kernel: deterministic, and fast enough for 250-step windows.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.features import EVENTS
from src.models.sequence import SequenceModel
from src.seq_data import SEQ_CATEGORICALS


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        assert d_model % heads == 0, "d_model must be divisible by the number of heads"
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        with sdpa_kernel(SDPBackend.MATH):
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d_model: int, heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d_model, ff_mult * d_model), nn.GELU(), nn.Linear(ff_mult * d_model, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.ln1(x)))
        return x + self.drop(self.ff(self.ln2(x)))


class TransformerModel(SequenceModel):
    def __init__(self, n_num: int, use_categoricals: bool = True, event_dim: int = 32, cat_dim: int = 4,
                 d_model: int = 128, layers: int = 3, heads: int = 4, ff_mult: int = 4, dropout: float = 0.1,
                 max_len: int = 256, positions: bool = True):
        super().__init__()
        sizes = [len(v) + 1 for v in SEQ_CATEGORICALS.values()]  # + padding code 0
        n_used = len(sizes) if use_categoricals else 1  # the event type is always used
        dims = [event_dim] + [cat_dim] * (n_used - 1)
        self.embeddings = nn.ModuleList(nn.Embedding(s, d, padding_idx=0) for s, d in zip(sizes, dims))
        self.input = nn.Linear(sum(dims) + n_num, d_model)
        self.position = nn.Embedding(max_len, d_model) if positions else None
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(d_model, heads, ff_mult, dropout) for _ in range(layers))
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, len(EVENTS))

    def forward(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        """cat [B, T, n_cat] int64, num [B, T, n_num] float32 -> logits [B, T, 14]."""
        T = cat.shape[1]
        x = [emb(cat[:, :, j]) for j, emb in enumerate(self.embeddings)] + [num]
        h = self.input(torch.cat(x, dim=-1))
        if self.position is not None:
            if T > self.position.num_embeddings:
                raise ValueError(f"window of {T} steps exceeds max_len {self.position.num_embeddings}")
            h = h + self.position(torch.arange(T, device=cat.device))
        h = self.drop(h)
        for block in self.blocks:
            h = block(h)
        return self.head(self.ln(h))
