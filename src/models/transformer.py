"""Causal (decoder-only) Transformer next-event model (deep model 2).

The step inputs are the same as the GRU's (embeddings + numeric inputs, mixed by a linear layer),
plus a learned embedding of the step's position. Then a stack of blocks, each with:

* causal self-attention: every step looks at all earlier steps (and itself) and takes a weighted
  average of what it finds there; the weights are learned from how relevant each step is.
  "Causal" means step t can never look at steps after t, so, as with the GRU, one pass over a
  sequence gives a valid prediction at every position;
* a small feed-forward network applied to every step on its own.

Unlike the GRU, attention can jump straight to any earlier event instead of passing information
along step by step.

The position embedding: with the full-history window (>= the longest sequence) the position is the
event's absolute index, which is allowed (DECISIONS #16). `positions=False` removes it (an ablation):
order then comes only from the causal mask and the log-gap inputs.

Attention uses PyTorch's plain ("math") kernel: it is deterministic, and fast enough for 250 steps.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.features import EVENTS
from src.models.sequence import SequenceModel, embed_step_inputs, make_step_embeddings


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention in which step t only attends to steps 0..t."""

    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        assert d_model % heads == 0, "d_model must be divisible by the number of heads"
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)  # queries, keys and values in one matrix multiplication
        self.proj = nn.Linear(d_model, d_model)     # mixes the heads' outputs back together

    def forward(self, x):
        """x [B, T, d_model] -> [B, T, d_model]."""
        batch, steps, d_model = x.shape
        head_dim = d_model // self.heads
        # Each step produces a query (what am I looking for?), a key (what do I contain?) and a value
        # (what do I pass on?). Split them, and split each into `heads` smaller parts that attend
        # independently: [B, T, 3 * d_model] -> [B, T, 3, heads, head_dim] -> [3, B, heads, T, head_dim].
        qkv = self.qkv(x).view(batch, steps, 3, self.heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv
        # softmax(q k^T / sqrt(head_dim)) v, with the scores of future steps masked out (is_causal=True).
        with sdpa_kernel(SDPBackend.MATH):
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                      dropout_p=self.dropout if self.training else 0.0)
        # Put the heads back side by side: [B, heads, T, head_dim] -> [B, T, heads, head_dim] -> [B, T, d_model].
        attended = attended.transpose(1, 2).reshape(batch, steps, d_model)
        return self.proj(attended)


class Block(nn.Module):
    """One Transformer block: attention, then a feed-forward network, each wrapped as

        x = x + Dropout(sublayer(LayerNorm(x)))

    The "x +" (a residual connection) lets information and gradients pass straight through, which
    keeps deep stacks easy to train. Normalising before each sublayer ("pre-LayerNorm") also helps.
    """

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
        """d_model: width of every step's vector; layers: number of blocks; heads: attention heads;
        ff_mult: the feed-forward layer is ff_mult times wider than d_model; max_len: longest window."""
        super().__init__()
        self.embeddings, embedded_dim = make_step_embeddings(use_categoricals, event_dim, cat_dim)
        self.input = nn.Linear(embedded_dim + n_num, d_model)
        self.position = nn.Embedding(max_len, d_model) if positions else None
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(d_model, heads, ff_mult, dropout) for _ in range(layers))
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, len(EVENTS))

    def forward(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        """cat [B, T, n_cat] int64, num [B, T, n_num] float32 -> next-event logits [B, T, 14]."""
        steps = cat.shape[1]
        h = self.input(embed_step_inputs(self.embeddings, cat, num))  # [B, T, d_model]
        if self.position is not None:
            if steps > self.position.num_embeddings:
                raise ValueError(f"window of {steps} steps exceeds max_len {self.position.num_embeddings}")
            # Attention by itself does not know the order of the steps; adding a learned vector
            # per position (0, 1, 2, ...) tells the model where each step is.
            h = h + self.position(torch.arange(steps, device=cat.device))
        h = self.drop(h)
        for block in self.blocks:
            h = block(h)
        return self.head(self.ln(h))
