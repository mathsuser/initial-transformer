"""Token IDs -> trainable vectors."""
import torch
from torch import nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, padding_idx=None, scale=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.scale = d_model ** 0.5 if scale else 1.0

    def forward(self, token_ids):
        """(B,T) integer token IDs -> (B,T,D) float tensor."""
        if token_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("token IDs must be integer tensors")
        return self.embedding(token_ids) * self.scale
