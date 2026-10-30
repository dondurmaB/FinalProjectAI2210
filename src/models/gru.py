"""GRU next-event model.

Each step's input is the concatenation of an embedding of the event type, small embeddings of the
other categoricals, and the numeric inputs (standardised sensors, log gap, missingness indicators,
optionally the LightGBM features). A linear layer mixes them, a unidirectional GRU carries the
history forward, and a linear head gives logits over the next event. The GRU only looks backwards,
so the output at step t depends on steps <= t only: one pass over a sequence predicts every position.
"""
import torch
from torch import nn

from src.features import EVENTS
from src.models.sequence import SequenceModel
from src.seq_data import SEQ_CATEGORICALS


class GRUModel(SequenceModel):
    def __init__(self, n_num: int, use_categoricals: bool = True, event_dim: int = 32, cat_dim: int = 4,
                 d_input: int = 128, hidden: int = 256, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        sizes = [len(v) + 1 for v in SEQ_CATEGORICALS.values()]  # + padding code 0
        n_used = len(sizes) if use_categoricals else 1  # the event type is always used
        dims = [event_dim] + [cat_dim] * (n_used - 1)
        self.n_cat = n_used
        self.embeddings = nn.ModuleList(nn.Embedding(s, d, padding_idx=0) for s, d in zip(sizes, dims))
        self.input = nn.Sequential(nn.Linear(sum(dims) + n_num, d_input), nn.LayerNorm(d_input), nn.GELU(),
                                   nn.Dropout(dropout))
        self.gru = nn.GRU(d_input, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, len(EVENTS)))

    def forward(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        """cat [B, T, n_cat] int64, num [B, T, n_num] float32 -> logits [B, T, 14]."""
        x = [emb(cat[:, :, j]) for j, emb in enumerate(self.embeddings)] + [num]
        out, _ = self.gru(self.input(torch.cat(x, dim=-1)))
        return self.head(out)
