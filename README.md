# Initial Transformer

*A `print("Hello, world!")` exercise in learning how language models work.*

## 1. Overview

This repository documents my implementation of a decoder-only Transformer in PyTorch.

The objective is to understand the architecture, training process, inference mechanisms, and computational requirements of a language model through implementation and systematic testing.

This is an educational engineering project, not an attempt to develop a competitive language model or introduce a novel architecture.

## 2. Architecture

The model implements:

- GPT-2 tokenization using the Hugging Face `transformers` library.
- Token embeddings and positional encodings (sinusoidal or learned).
- Causal multi-head self-attention.
- Position-wise feed-forward networks.
- Stacked Transformer decoder blocks.
- Layer normalization and next-token prediction.
- Cross-entropy loss and Adam optimization.
- Autoregressive inference using greedy or stochastic decoding, with temperature and top-k filtering.

Model dimensions and training settings are configurable.

See [`docs/project-architecture.md`](docs/project-architecture.md) for the implementation structure.

## 3. Installation

**Requirements:** Python 3.11+, PyTorch, and `uv`.

From the repository root:

`uv sync --group notebooks`

The notebooks dependency group includes Matplotlib, which the training script uses for visualization.

## 4. Usage

**Run training**

`uv run python scripts/train_from_scratch.py`

The training script reads `corpus/sample.txt`, trains the model, reports training and hardware metrics, and saves:

- Model checkpoint: `checkpoints/tiny_decoder.pt`
- Training plots: `artifacts/training_metrics.png`

**Run inference**

`uv run python scripts/run_inference.py`

Run training first to create the checkpoint.

**Device note:** The current training script explicitly selects MPS. On systems without Apple Silicon, change `RuntimeConfig(device="mps")` to `RuntimeConfig(device="auto")`.

## 5. Testing

The project includes automated tests covering:

- Transformer components, tensor dimensions, and causal attention.
- Data preparation and next-token targets.
- Model loss and gradient computation.
- Training, validation, and optimizer behaviour.
- Computational monitoring and memory measurements.
- Greedy decoding, stochastic sampling, and top-k filtering.
- Training-history visualization.
- End-to-end training and inference integration.

Run all tests:

`uv run pytest`

Testing methodology and coverage are documented in [`docs/testing-suite.md`](docs/testing-suite.md).

## 6. Computational Monitoring

The implementation reports:

- Model parameter counts and component breakdown.
- Estimated forward and training FLOPs.
- Execution times and throughput.
- CPU and available accelerator memory statistics.
- Training and validation losses.
- Gradient norms and validation perplexity.

FLOP estimates are analytical approximations, not direct hardware measurements.

## 7. Limitations

- The default training corpus is small and intended for implementation testing.
- The project does not demonstrate general-purpose language understanding or competitive text generation.
- The tokenizer is reused from an existing library rather than implemented from scratch.
- The inference implementation does not use a KV cache.
- The project has not been benchmarked against established language models.

## 8. Documentation

- [`docs/project-architecture.md`](docs/project-architecture.md) — Implementation and repository structure.
- [`docs/testing-suite.md`](docs/testing-suite.md) — Automated testing objectives.


## 9. Learning Outcomes

- PyTorch execution semantics: Developed practical familiarity with PyTorch modules, decorators such as @torch.no_grad(), and model execution modes (train() and eval()), including their effects on gradient tracking and model behaviour.

- Software testing methodology: Learned to design behavioural tests using pytest and monkeypatch, particularly to intercept function calls, inspect intermediate computations, and verify invariants without modifying the underlying implementation.

- Hardware-aware model engineering: Implemented a monitoring framework extending beyond training loss and generalisation error to examine computational workload, execution time, throughput, parameter distribution, and CPU/accelerator memory consumption, distinguishing analytical estimates from measured quantities.
## 10. License

MIT — see [LICENSE](LICENSE).
