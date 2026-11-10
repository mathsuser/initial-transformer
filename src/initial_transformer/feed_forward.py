"""Transformer positionwise feed-forward network."""
from torch import nn


class PositionwiseFeedForward(nn.Module):
    """FFN(x)=W2 activation(W1 x + b1)+b2, independently at each position."""
    def __init__(self, d_model, d_ff, dropout=0.0, activation="relu"):
        super().__init__()
        if activation not in ("relu", "gelu"):
            raise ValueError("activation must be relu or gelu")
        act = nn.ReLU() if activation == "relu" else nn.GELU()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), act, nn.Linear(d_ff, d_model), nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)
