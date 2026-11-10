"""A *pre-norm* GPT-style decoder block; no encoder cross-attention."""
from torch import nn
from .attention import MultiHeadSelfAttention
from .feed_forward import PositionwiseFeedForward


class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0, activation="gelu"):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout, activation)

    def forward(self, x, key_padding_mask=None):
        x = x + self.self_attn(self.ln1(x), key_padding_mask)
        x = x + self.ffn(self.ln2(x))
        return x
