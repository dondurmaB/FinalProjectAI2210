"""What every sequence model (GRU, Transformer, generator) has in common.

The shared training loop (src/train_seq.py) only needs three things from a model:

* forward(cat, num): the model's raw output for every step of a batch of sequences;
* event_logits(output): the next-event scores (logits) [B, T, 14] inside that output;
* loss(output, batch): the training loss, averaged over the steps that have a next event.

A plain classifier only defines forward. The generator also predicts the time gap, so its forward
returns more than logits, and it adds the gap's loss in loss().

Shapes used in the comments: B = sequences in the batch, T = steps per sequence.
"""
import torch
from torch import nn
from torch.nn import functional as F

from src.seq_data import SEQ_CATEGORICALS


def make_step_embeddings(use_categoricals: bool, event_dim: int, cat_dim: int):
    """One embedding table per categorical input, and the total width of their outputs.

    An embedding turns a category code into a small learned vector (e.g. TEMP_WARNING -> 32 numbers),
    so that similar events can end up with similar vectors. The event type gets a larger vector
    (event_dim) than the other categoricals (cat_dim each), because it carries most of the information.
    With use_categoricals=False only the event type is used.

    Code 0 is padding: padding_idx=0 keeps its vector at zero and never updates it.
    """
    vocab_sizes = [len(values) + 1 for values in SEQ_CATEGORICALS.values()]  # + 1 for the padding code 0
    n_used = len(vocab_sizes) if use_categoricals else 1  # the event type always comes first
    dims = [event_dim] + [cat_dim] * (n_used - 1)
    embeddings = nn.ModuleList(nn.Embedding(size, dim, padding_idx=0) for size, dim in zip(vocab_sizes, dims))
    return embeddings, sum(dims)


def embed_step_inputs(embeddings: nn.ModuleList, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
    """The input vector of every step: all categorical embeddings and the numeric inputs, side by side.

    cat [B, T, n_cat] int64 codes, num [B, T, n_num] float32  ->  [B, T, sum of embedding dims + n_num]
    """
    parts = [embedding(cat[:, :, j]) for j, embedding in enumerate(embeddings)]
    parts.append(num)
    return torch.cat(parts, dim=-1)


class SequenceModel(nn.Module):
    def event_logits(self, output):
        """The next-event logits [B, T, 14]; for a plain classifier, that is the whole output."""
        return output

    def loss(self, output, batch: dict):
        """Mean cross-entropy (= log loss) over all steps that have a next event.

        batch["event"]: [B, T] next-event codes, -1 where there is none (ignored by the loss).
        cross_entropy expects [N, classes] scores and [N] labels, so the B and T axes are flattened.
        """
        logits = self.event_logits(output)
        n_classes = logits.shape[-1]
        return F.cross_entropy(logits.reshape(-1, n_classes), batch["event"].reshape(-1), ignore_index=-1)
