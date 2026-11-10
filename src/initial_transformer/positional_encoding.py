"""Two positional encoding choices: original 2017 sinusoidal; learned absolute."""
import math
import torch
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    """PE[p,2i]=sin(p/10000^(2i/D)), PE[p,2i+1]=cos(...)."""
    def __init__(self, d_model, max_seq_len):
        super().__init__()
        if d_model < 1:
            raise ValueError("d_model must be positive")
        positions = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
        inv_freq = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                             * (-math.log(10000.0) / d_model))
        angles = positions * inv_freq.unsqueeze(0)
        pe = torch.zeros(max_seq_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles[:, :pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x, start_pos=0):
        """(B,T,D) -> (B,T,D), with start_pos for explicit position offsets."""
        t = x.shape[1]
        if t + start_pos > self.pe.shape[0]:
            raise ValueError("Sequence exceeds max_seq_len")
        return x + self.pe[start_pos:start_pos + t].to(dtype=x.dtype).unsqueeze(0)


class LearnedPositionalEncoding(nn.Module):
    """Absolute position embedding, trained jointly with the model."""
    def __init__(self, d_model, max_seq_len):
        super().__init__()
        self.position_embedding = nn.Embedding(max_seq_len, d_model)

    def forward(self, x, start_pos=0):
        t = x.shape[1]
        if t + start_pos > self.position_embedding.num_embeddings:
            raise ValueError("Sequence exceeds max_seq_len")
        positions = torch.arange(start_pos, start_pos + t, device=x.device)
        return x + self.position_embedding(positions).unsqueeze(0)
