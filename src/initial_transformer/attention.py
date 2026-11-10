"""Causal scaled dot-product self-attention from explicit linear projections.

Educational clarity takes priority over fused kernels / FlashAttention.
Right-padded batches can pass key_padding_mask=True at valid positions. This option is not currently supported in the implementation. 
"""
import math
import torch
from torch import nn


class SingleHeadSelfAttention(nn.Module):
    """Head: (B,T,D) -> (B,T,H); optionally returns weights (B,T,T)."""
    def __init__(self, d_model, head_dim, dropout=0.0):
        super().__init__()
        self.head_dim = head_dim
        self.q_proj = nn.Linear(d_model, head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, head_dim, bias=False)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None, return_weights=False):
        b, t, _ = x.shape
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        causal_mask = torch.ones(t, t, device=x.device, dtype=torch.bool).tril()
        allowed = causal_mask.unsqueeze(0)
        if key_padding_mask is not None:
            if key_padding_mask.shape != (b, t):
                raise ValueError("key_padding_mask must have shape (B,T)")
            allowed = allowed & key_padding_mask.to(torch.bool).unsqueeze(1)
        if not bool(allowed.any(dim=-1).all()):
            raise ValueError("Each query must have >=1 valid key; use right padding")
        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        output = self.attn_dropout(weights) @ v
        return (output, weights) if return_weights else output


class MultiHeadSelfAttention(nn.Module):
    """Independent heads, concatenate, output-project back to D."""
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        head_dim = d_model // n_heads
        self.heads = nn.ModuleList([
            SingleHeadSelfAttention(d_model, head_dim, dropout)
            for _ in range(n_heads)
        ])
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None, return_weights=False):
        if return_weights:
            pairs = [head(x, key_padding_mask, return_weights=True)
                     for head in self.heads]
            joined = torch.cat([item[0] for item in pairs], dim=-1)
            weights = torch.stack([item[1] for item in pairs], dim=1)
            return self.residual_dropout(self.out_proj(joined)), weights
        joined = torch.cat([head(x, key_padding_mask) for head in self.heads], dim=-1)
        return self.residual_dropout(self.out_proj(joined))
