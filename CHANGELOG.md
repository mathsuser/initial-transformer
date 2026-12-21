# Changelog

## [Unreleased]

### Training and checkpointing
- Added resumable checkpoints that preserve model, optimiser, data-loader, random-number-generator, training-history and scheduler state.
- Added configurable checkpoint frequency and retention, checkpoint compatibility checks and best-model state restoration.

### Configuration and CLI
- Added YAML-based training configuration and CLI overrides for fresh runs.
- Added fresh and resume modes, including the ability to select a fresh-run output directory or resume an existing run.
- Documented the CLI configuration contract and expanded checkpointing test coverage.

## [v0.3.0] — 2026-12-15

### Training dynamics
- Added support for SGD, Adam and AdamW with configurable optimiser options.
- Added gradient accumulation, gradient clipping, block-wise gradient and update norms, and visualisation of clipped gradients.
- Separated sampling randomness from model initialisation and dropout randomness.

### Learning-rate scheduling
- Added constant, exponential, linear, polynomial and cosine decay policies with optional warm-up.
- Integrated scheduler configuration, validation, training-history recording and schedule visualisation.

### Checkpointing
- Added best-model checkpointing based on validation loss.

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