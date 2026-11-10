"""Standalone causal decoder-only Transformer LM built from local components."""
from dataclasses import asdict, dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .embeddings import TokenEmbedding
from .positional_encoding import SinusoidalPositionalEncoding, LearnedPositionalEncoding
from .decoder_block import DecoderBlock
from .config import ModelConfig



class DecoderOnlyTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        # 1. Store the configuration
        self.config = config
        # 2. Create the embedding layers, positional encoding, and dropout
        self.tokens = TokenEmbedding(config.vocab_size, config.d_model,
                                     padding_idx=None,
                                     scale=config.scale_embeddings)
        cls = (SinusoidalPositionalEncoding if config.positional == "sinusoidal"
               else LearnedPositionalEncoding)
        self.positions = cls(config.d_model, config.max_seq_len)
        self.input_dropout = nn.Dropout(config.dropout)
        # 3. Create the stack of decoder blocks, final layer norm, and LM head
        self.blocks = nn.ModuleList([
            DecoderBlock(config.d_model, config.n_heads, config.d_ff,
                         config.dropout, config.activation)
            for _ in range(config.n_layers)
        ])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, input_ids, targets=None, key_padding_mask=None):
        """Input IDs (B,T) -> logits (B,T,V), optional scalar next-token loss.

        If targets provided, they must be ALREADY shifted by one position.
        Padding targets (ID=pad_id) are ignored in the cross-entropy loss.
        """
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (B,T)")
        _, t = input_ids.shape
        if t > self.config.max_seq_len:
            raise ValueError("input length exceeds max_seq_len")
        x = self.input_dropout(self.positions(self.tokens(input_ids)))
        for block in self.blocks:
            x = block(x, key_padding_mask)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError("targets must have shape (B,T)")
            loss = F.cross_entropy(logits.reshape(-1, self.config.vocab_size),
                                   targets.reshape(-1), ignore_index=-100)
        return logits, loss

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

