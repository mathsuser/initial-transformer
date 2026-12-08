
# config.py
"""
This module defines configuration classes for the model, data, training, and runtime settings.
PS: the pad_id parameter in ModelConfig is not used in the current implementation, but it is included for potential future use. 
"""


from dataclasses import dataclass
import torch
import math

ALLOWED_OPTIMIZERS = {"SGD", "Adam", "AdamW"} # List of supported optimizers for this project

@dataclass # the @dataclass decorator is used to automatically generate special methods like __init__() and __repr__() for the class, making it easier to create and manage configuration objects.
class ModelConfig: # this class defines the configuration parameters for the model
    vocab_size: int
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 512
    max_seq_len: int = 32
    dropout: float = 0.1
    positional: str = "sinusoidal"
    activation: str = "gelu"
    scale_embeddings: bool = False
    pad_id: int | None = None # this parameter is used to specify the padding token ID for the model. If set to None, no padding token is used. It is important for handling variable-length sequences in the input data.

    def __post_init__(self):
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

        if self.d_model <= 0:
            raise ValueError("d_model must be positive")

        if self.n_heads <= 0:
            raise ValueError("n_heads must be positive")

        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        if self.n_layers <= 0:
            raise ValueError("n_layers must be positive")

        if self.d_ff <= 0:
            raise ValueError("d_ff must be positive")

        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")

        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")

        if self.positional not in {"sinusoidal", "learned"}:
            raise ValueError("positional must be 'sinusoidal' or 'learned'")

        if self.activation not in {"relu", "gelu"}:
            raise ValueError("activation must be 'relu' or 'gelu'")


@dataclass
class DataConfig: # this class defines the configuration parameters for the data processing
    train_fraction: float = 0.9
    context_length: int = 32
    train_stride: int = 8
    val_stride: int = 32
    micro_batch_size: int = 8

    def __post_init__(self):
        if not (0.0 < self.train_fraction < 1.0):
            raise ValueError("train_fraction must be in (0, 1)")

        if self.context_length <= 0:
            raise ValueError("context_length must be positive")

        if self.train_stride <= 0:
            raise ValueError("train_stride must be positive")

        if self.val_stride <= 0:
            raise ValueError("val_stride must be positive")

        if self.micro_batch_size <= 0:
            raise ValueError("batch_size must be positive")


@dataclass
class TrainingConfig: # this class defines the configuration parameters for the training process
    optimizer_name: str = "Adam"
    optimizer_kwargs: dict | None = None
    num_steps: int = 200
    seed: int = 42
    eval_every: int = 50
    log_every: int = 10
    train_eval_seed: int = 42
    train_eval_subset_size: int = 256
    sampling_seed: int = 47
    gradient_clipping: bool = False
    max_norm: float  = 1.0
    gradient_accumulation_steps: int = 8
    def __post_init__(self):

        if self.optimizer_name not in ALLOWED_OPTIMIZERS:
            raise ValueError(f"Unsupported optimizer: {self.optimizer_name}. Choose from {ALLOWED_OPTIMIZERS}")

        if self.num_steps <= 0:
            raise ValueError("num_steps must be positive")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.train_eval_seed < 0:
            raise ValueError("train_eval_seed must be non-negative")
        if self.sampling_seed < 0:
            raise ValueError("sampling_seed must be non-negative")
        if self.train_eval_subset_size <= 0:
            raise ValueError("train_eval_subset_size must be positive")
        if self.eval_every <= 0:
            raise ValueError("eval_every must be positive")
        if self.log_every <= 0:
             raise ValueError("log_every must be positive")
        if self.max_norm <= 0 or not math.isfinite(self.max_norm):
            raise ValueError("max_norm must be positive and finite. ")
        if not isinstance(self.gradient_accumulation_steps, int):
            raise TypeError("gradient_accumulation_steps must be an integer.")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1.")
        




@dataclass
class RuntimeConfig:
    device: str = "auto"

    def __post_init__(self):
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("device must be auto, cpu, cuda or mps")

        # Resolve "auto" to an available device
        if self.device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"


@dataclass
class InferenceConfig:
    max_new_tokens: int = 50
    temperature: float = 1.0
    top_k: int | None = None
    eos_id: int | None = None
    greedy: bool = False
    seed: int = 42

    def __post_init__(self):
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be positive")

        if self.temperature <= 0:
            raise ValueError("temperature must be positive")

        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be positive")

        if self.eos_id is not None and self.eos_id < 0:
            raise ValueError("eos_id must be non-negative")
        if self.seed < 0:
            raise ValueError("seed must be non-negative") 