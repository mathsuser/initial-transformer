# Changelog

## [v0.2.0] — 2026-12-02

### Data engineering
- Separated corpus preprocessing from model training.
- Established a prepared dataset contract with metadata persistence.

### Software engineering
- Modularised training and inference workflows.
- Separated configuration, execution and monitoring responsibilities.
- Implemented reusable training-subset construction.
- Introduced automatic and explicit checkpoint selection.

### Experiment engineering
- Introduced unique training and inference run identifiers.
- Implemented configuration, model profile, numerical history and runtime metrics persistence.
- Associated trained model checkpoints with individual experimental runs.
- Automated training reports and diagnostic visualisations.
- Implemented multiple-prompt inference and output persistence.

## Initial implementation — Untagged

- Implemented a decoder-only Transformer from scratch using Python and PyTorch.
- Implemented next-token prediction, training and autoregressive generation.
- Introduced training diagnostics and computational workload estimation.
- Conducted initial training experiments on the Tiny Shakespeare corpus.