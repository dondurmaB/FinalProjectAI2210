"""GRU next-event model (deep model 1).

For every step:

    embeddings of the categoricals + numeric inputs     (what happened at this step)
      -> Linear + LayerNorm + GELU + Dropout            (mix them into one d_input vector)
      -> GRU                                            (update a memory of the history so far)
      -> Dropout + Linear                               (scores for the 14 possible next events)

A GRU (gated recurrent unit) reads the sequence from left to right and keeps a hidden state: a vector
that summarises everything seen so far. Its gates learn what to keep and what to forget at each step.
Because it only looks backwards, the output at step t depends on steps <= t only, so one pass over a
sequence gives a valid prediction at every position at once.
"""
import torch
from torch import nn

from src.features import EVENTS
from src.models.sequence import SequenceModel, embed_step_inputs, make_step_embeddings


class GRUModel(SequenceModel):
    def __init__(self, n_num: int, use_categoricals: bool = True, event_dim: int = 32, cat_dim: int = 4,
                 d_input: int = 128, hidden: int = 256, layers: int = 2, dropout: float = 0.3):
        """n_num: numeric inputs per step; hidden: size of the GRU's memory; layers: stacked GRUs."""
        super().__init__()
        self.embeddings, embedded_dim = make_step_embeddings(use_categoricals, event_dim, cat_dim)
        self.input = nn.Sequential(
            nn.Linear(embedded_dim + n_num, d_input),
            nn.LayerNorm(d_input),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Dropout between stacked GRU layers only exists when there are at least two layers.
        self.gru = nn.GRU(d_input, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, len(EVENTS)))

    def forward(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        """cat [B, T, n_cat] int64, num [B, T, n_num] float32 -> next-event logits [B, T, 14]."""
        step_inputs = self.input(embed_step_inputs(self.embeddings, cat, num))  # [B, T, d_input]
        gru_states, _ = self.gru(step_inputs)  # [B, T, hidden]: the memory after each step
        return self.head(gru_states)
