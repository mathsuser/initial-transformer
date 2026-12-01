
# Current repository tree:

initial-transformer/
├── corpus/                         # Sample text used by the project
│   └── sample.txt
├── docs/                           # Project, feasibility, and testing documentation
│   ├── feasibility-test.md
│   ├── project-architecture.md
│   └── testing-suite.md
├── scripts/                        # Training and inference entry points. These are the legacy scripts of the project. 
│   ├── inference_legacy.py            # Generate text from a prompt
│   └── train_legacy.py       # Train and report on the decoder-only model
├── src/
│   └── initial_transformer/        # Installable Python package
│       ├── __init__.py             # Package entry point
│       ├── attention.py            # Causal self-attention layers
│       ├── config.py               # Model, data, training, and runtime configs
│       ├── data.py                 # Corpus handling and next-token datasets
│       ├── decoder_block.py        # Transformer decoder block
│       ├── embeddings.py           # Token embeddings
│       ├── feed_forward.py         # Position-wise feed-forward network
│       ├── inference.py            # Autoregressive text generation
│       ├── model.py                # Decoder-only Transformer assembly
│       ├── monitoring.py           # Timing, memory, parameter, and FLOP metrics
│       ├── positional_encoding.py  # Sinusoidal and learned position encodings
│       ├── tokenizer.py            # Text tokenization and decoding
│       ├── training.py             # Training steps and evaluation
│       └── visualize.py            # Training-history plots
├── tests/                          # Automated tests by component and workflow
│   ├── test_components.py
│   ├── test_config.py
│   ├── test_data.py
│   ├── test_inference.py
│   ├── test_integration.py
│   ├── test_model.py
│   ├── test_monitoring.py
│   ├── test_tokenizer.py
│   ├── test_training.py
│   └── test_visualize.py

├── .gitignore                      # Ignored files and generated directories
├── .python-version                 # Project Python version
├── LICENSE                         # Project license
├── README.md                       # Project overview and usage
├── pyproject.toml                  # Project metadata, dependencies, and tooling
└── uv.lock                         # Locked dependency versions

# Component Breakdown


1. Core Source Code (`src/initial_transformer/`)

Instead of stuffing everything into one massive file, break the project into clear architectural steps:
- `tokenizer.py`: Contains the logic to turn text strings into integer IDs. If implementing from scratch, this will house the custom Byte-Pair Encoding (BPE) tokenization implementation. In the current implementation, the GPT-2 tokenizer is used  via transformers library. 
- `data.py`: Defines a custom torch.utils.data.Dataset that takes tokenized integers, sets the context window length $T$, and creates the input pairs $(X, Y)$ where $Y$ is the next-token target shifted by 1.
- `model.py`: Defines `DecoderOnlyTransformer`, which combines token embeddings, positional encodings, decoder blocks, normalization, dropout, and the vocabulary projection. It uses PyTorch layers directly for dropout, layer normalization, and the output projection, and uses `torch.nn.functional.cross_entropy` when targets are provided. Its local Python-file dependencies are:
    - `config.py`: Provides `ModelConfig`, which supplies the model dimensions and options.
    - `embeddings.py`: Provides `TokenEmbedding`.
    - `positional_encoding.py`: Provides sinusoidal and learned positional encodings.
    - `decoder_block.py`: Provides the repeated `DecoderBlock` layers. Each block also depends on:
        - `attention.py`: Provides `MultiHeadSelfAttention`.
        - `feed_forward.py`: Provides `PositionwiseFeedForward`.

2. Main Scripts (`scripts/train_legacy.py` and `scripts/inference_legacy.py`)

Both command-line scripts live in `scripts/`. From the repository root, run training with `uv run python scripts/train_legacy.py` or inference with `uv run python scripts/inference_legacy.py`. Inference requires the checkpoint at `checkpoints/tiny_decoder.pt`.
- `train_legacy.py`: Initializes the config, model, data loader, optimizer (Adam is used in this project), and steps. This script handles the forward pass, computes the cross-entropy loss, runs backpropagation, adjusts gradients, and prints progress regularly at a given input frequency. The script also displays training performance and checkpoints the trained model.  
- `inference_legacy.py`: Implements autoregressive generation. It takes a text prompt, tokenizes it, feeds it into a trained model checkpoint, samples from the top logits (using Top-K, Temperature or Greedy sampling), appends the new token, and decodes the result back to text. The script runs 
- New scripts are improved versions of the legacy scripts. Further scripts include preprocessing scripts for specific datasets consider in upcoming steps. 
3. Tests (`tests/`)

- `test_components.py`: Verifies positional encodings, attention shapes and causal behavior, feed-forward position-wise behavior, and decoder-block output shape.
- `test_config.py`: Checks configuration defaults and valid runtime settings, and rejects invalid configuration values.
- `test_data.py`: Verifies that dataset samples produce correctly shifted input and next-token target sequences.
- `test_inference.py`: Tests greedy and sampled generation, top-k filtering, reproducibility, context-window handling, EOS stopping, mode restoration, and gradient isolation.
- `test_integration.py`: Exercises a small end-to-end workflow from dataset construction through training and text generation.
- `test_model.py`: Checks model output shape, finite loss and gradients, and causal independence from future tokens.
- `test_monitoring.py`: Checks timing and logging behavior, device synchronization, memory reporting, parameter counts, and FLOP estimates.
- `test_tokenizer.py`: Verifies text tokenization, attention-mask values, and decoding back to the original text.
- `test_training.py`: Checks training updates and stability, token counting, evaluation scheduling, and evaluation behavior across devices.
- `test_visualize.py`: Verifies training-history plots, optional metrics, plotted values, and errors for invalid histories.

# Engineering Setup

The project setup follows these conventions:

1. **Environment and dependencies:** The project requires Python 3.11 or later and uses `uv`; `pyproject.toml` defines the package and dependencies, while `uv.lock` records resolved versions.
2. **Package and configuration:** Source code is in `src/initial_transformer/`. Configuration is defined with Python dataclasses in `config.py`, not YAML files.
3. **Command-line scripts:** From the repository root, run training with `uv run python scripts/train_from_scratch.py` or inference with `uv run python scripts/run_inference.py`. Inference requires `checkpoints/tiny_decoder.pt`.
4. **Tests:** Tests are in `tests/` and run with `uv run pytest`.

