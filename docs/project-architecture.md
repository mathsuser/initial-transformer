
# A first minimal architecture: 

initial-transformer/
├── configs/                     # Model architecture and training configs
│   ├── gpt2_small.yaml
│   └── tinyshakespeare.yaml
├── data/                        # Raw text data and preprocessing output
│   ├── raw/
│   └── tokenized/
├── src/                         # Core implementation source code
│   └── initial-transformer/
│       ├── __init__.py
│       ├── dataset.py           # PyTorch Dataset, DataLoaders, and batching
│       ├── tokenizer.py         # Custom or wrapper BPE/Tiktoken tokenizer
│       ├── modules.py           # Core Attention, MLP, and LayerNorm layers
│       ├── model.py             # Full Transformer assembly (Encoder/Decoder)
│       └── utils.py             # Basic helper functions (seeding, logging)
├── tests/                       # Unit tests to verify tensor shapes
│   ├── test_attention.py
│   └── test_model.py
├── .gitignore
├── pyproject.toml               # Package manager / virtual env configurations
├── README.md                    # Project explanation and mathematical references
├── generate.py                  # Autoregressive text generation / inference script
└── train.py                     # Main training loop execution script

# Component Breakdown


1. Core Source Code (src/llm/)

Instead of stuffing everything into one massive file, break the project into clear architectural steps:
- tokenizer.py: Contains the logic to turn text strings into integer IDs. If implementing from scratch, this will house the custom Byte-Pair Encoding (BPE) tokenization implementation.
- dataset.py: Defines a custom torch.utils.data.Dataset that takes tokenized integers, sets the context window length (T), and creates the input pairs (X, Y) where Y is the next-token target shifted by 1.
- modules.py: Contains the individual layers of the architecture. One should code MultiHeadAttention, FeedForward (MLP), and RMSNorm or standard LayerNorm here. Keeping them isolated makes it easier to track and debug tensor shape transformations. 
- model.py: Assembles the building blocks from modules.py into a cohesive model. This contains the TransformerBlock and the final Transformer wrapper (combining Token Embeddings, Positional Encodings, stacked blocks, and the final linear projection layer mapping back to vocabulary logits). 

2. Main Scripts (train.py and generate.py)

Keep the entry point files at the root of the repository for clean command-line execution: 
- train.py: Initializes the config, model, data loader, optimizer (typically AdamW), and steps through epochs. This script handles the forward pass, computes the cross-entropy loss, runs backpropagation, adjusts gradients, and prints progress bars via tqdm. 
- generate.py: Implements autoregressive generation. It takes a text prompt, tokenizes it, feeds it into a trained model checkpoint, samples from the top logits (using Top-K, Top-p, or Temperature), appends the new token, and decodes the result back to text. 

3. Shape Tests (tests/)

Transformers fail silently. If a dimension is accidentally permuted, the model might compile but will never converge. Writing simple pytest unit tests ensures components are solid:
- Pass a dummy tensor (batch_size, sequence_length, embedding_dim) through the MultiHeadAttention block to explicitly assert that the output tensor exactly mirrors the input shape.

# Recommended Engineering Setup

To manage the environment cleanly like a modern developer, use modern package management options:
1. Dependency Configuration (pyproject.toml): Use modern tools like uv or traditional pip configurations to manage dependencies. Install the package in editable mode (pip install -e .) so that local code files can be globally imported across scripts without dealing with sys.path hacks.
2. Configuration Management: Rather than hardcoding dimensions (like d_model, n_heads, n_layers) into code, manage them using structured YAML configurations. This allows to test a tiny model configuration locally before attempting to upscale parameters.


# The config files:

Developers use multiple configuration files to separate the technical specification of the model architecture from the practical constraints of the training run. Having a single config file leads to messy code changes when switching environments.

## Why Two Separate Config Files?

- model_config (The Blueprint): This defines the immutable shape of the neural network. It controls parameters like layer counts, attention heads, and vocabulary size. Changing these parameters alters the actual architecture, meaning weights from a different configuration cannot be loaded.
- training_config (The Environment): This defines how the model is trained. It controls hardware constraints, optimization paths, and data paths. We change this file constantly depending on whether we are running a quick local test or spinning up a multi-GPU cloud instance, all while keeping the model architecture exactly the same.

1. Model Configuration Template (configs/gpt2_small.yaml)

This file is fed directly into Transformer initialization class. It remains completely static once training begins.

```
# ==============================================================================
# MODEL ARCHITECTURE BLUEPRINT (GPT-2 Small Equivalent)
# ==============================================================================

model_name: "transformer-scratch-small"

# Vocabulary & Tokenization
vocab_size: 50257          # Size of the tokenizer vocabulary

# Structural Dimensions
max_seq_len: 1024         # Context window size (T)
n_embd: 768               # Hidden dimension / embedding vector size (C)
n_layer: 12               # Number of stacked Transformer blocks
n_head: 12                # Number of attention heads (n_embd must be divisible by n_head)

# Regularization & Initialization
dropout: 0.1              # Dropout probability across attention and MLP layers
bias: true                # True: match GPT-2; False: match Llama (faster, cleaner)
norm_type: "layer_norm"   # "layer_norm" or "rms_norm"
```

2. Training Configuration Template (configs/train_tinyshakespeare.yaml)

This file is consumed by train.py. It changes based on the dataset, the compute budget, and the machine we are currently working on.
```
# ==============================================================================
# TRAINING ENVIRONMENT & HYPERPARAMETERS
# ==============================================================================

# Data Paths
dataset_name: "tinyshakespeare"
train_data_path: "data/tokenized/tinyshakespeare_train.bin"
val_data_path: "data/tokenized/tinyshakespeare_val.bin"

# Optimization Hyperparameters
batch_size: 64            # Micro-batch size per forward/backward pass
gradient_accumulation_steps: 4  # Simulates a larger batch size (Effective Batch = 64 * 4 = 256)
learning_rate: 6.0e-4     # Max learning rate for AdamW
weight_decay: 0.1         # Regularization on weights
beta1: 0.9                # AdamW optimizer beta1
beta2: 0.95               # AdamW optimizer beta2
grad_clip: 1.0            # Value to clip gradients at to prevent explosion

# Learning Rate Schedule
lr_decay_iters: 600000    # Total iterations to decay learning rate over
warmup_iters: 2000        # Linear warmup iterations

# System & Compute Hardware
device: "cuda"            # "cuda", "cpu", or "mps" for Apple Silicon
mixed_precision: "bf16"   # "fp32", "fp16", or "bf16" (highly recommended if supported)
num_workers: 4            # PyTorch DataLoader CPU workers

# Logging & Checkpointing
log_interval: 10          # Print loss every X iterations
eval_interval: 250        # Run validation loop every X iterations
out_dir: "checkpoints/"   # Directory to save model .pt files
```

## How to Parse and Use Them in Code

In the src/initial-transformer/utils.py or directly inside train.py, use Python's built-in dictionary unpacking to seamlessly load these structures:
```
import yaml
from src.llm.model import Transformer

# 1. Load the configs
with open("configs/gpt2_small.yaml", "r") as f:
    model_dict = yaml.safe_load(f)

with open("configs/train_tinyshakespeare.yaml", "r") as f:
    train_dict = yaml.safe_load(f)

# 2. Instantiate the model dynamically using kwargs unpacking
# This maps keys like `vocab_size` and `n_embd` directly to the class __init__
model = Transformer(**model_dict)
model.to(train_dict["device"])

print(f"Initialized {model_dict['model_name']} on {train_dict['device']}.")
```
