"""What the shared training loop (src/train_seq.py) needs from a sequence model.

forward(cat, num) returns the model's raw output for every step; event_logits(output) picks out the
next-event logits [B, T, 14]; loss(output, batch) is the training loss averaged over valid positions.
A plain classifier only overrides forward. The generator also predicts the next gap, so it returns
more than logits and adds its gap likelihood in loss().
"""
from torch import nn
from torch.nn import functional as F


class SequenceModel(nn.Module):
    def event_logits(self, output):
        return output

    def loss(self, output, batch: dict):
        """batch["event"]: [B, T] next-event codes, -1 where there is none (ignored)."""
        logits = self.event_logits(output)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch["event"].reshape(-1), ignore_index=-1)
