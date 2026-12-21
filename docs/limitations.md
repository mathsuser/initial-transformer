# Limitations

*AI-generated file — human-identified limitations.*

## L1 — Delayed configuration validation

**Status:** Known limitation; deferred.

**Identified:** December 20, 2026.

### Description

A valid YAML configuration can become semantically invalid after applying CLI overrides. Although CLI parsing validates argument types and permitted choices where specified, semantic validation occurs during configuration dataclass instantiation or downstream validation.

The current execution pipeline can create a run directory, compute dataset hashes and load datasets before all configuration dataclasses have been instantiated and validated.

### Origin

The configuration dataclasses were originally designed for programmatic instantiation, before CLI and external configuration support were introduced.

### Impact

Invalid inputs can cause unnecessary computation and leave incomplete run directories. Errors detected during configuration instantiation occur before the training loop begins, requiring the user to correct the input and restart the workflow.

### Future improvement

Reconsider execution ordering so that configuration validation occurs as early as dependencies permit, before avoidable computation and filesystem side effects. Preserve existing semantic validation rather than duplicating it in the CLI layer.

No implementation change is required at the current stage.

## L2 — Fragmented test setup and architecture coupling

**Status:** Known limitation; deferred.

**Identified:** December 21, 2026.

### Description

Tests involving training, inference and monitoring use different model implementations and locally defined training cases, input tensors and batches. Some tests of general framework behaviour instantiate `DecoderOnlyTransformer` even where the behaviour under test does not inherently depend on that architecture.

For example, `test_training.py` and `test_monitoring.py` separately define `_make_training_case()` and `_train_case_model()`. Training and checkpointing tests define controlled differentiable models, while inference tests define a controlled model with predictable logits and repeatedly construct input tensors. The existing `training_helpers.py` centralises training history initialization but not model or batch construction.

### Origin

The testing suite was developed incrementally alongside individual framework components, with test setup defined according to the immediate requirements of each component.

### Impact

Duplicated setup increases maintenance effort and makes consistent changes across relevant tests more difficult. Unnecessary dependence on the decoder-only Transformer also limits the portability of tests intended to verify model-agnostic framework behaviour.

### Future improvement

Refactor the relevant tests around shared, reusable model factories, training-case helpers and batch fixtures. Standardise common training and inference inputs where their semantics permit reuse, and reduce duplicated model definitions and setup logic. Preserve fresh model and data state for independent tests.

Retain specialised controlled models and batches where required for numerical reference calculations, failure injection or deterministic inference. Preserve architecture-specific tests and real-model integration coverage. The objective is generic, reusable test infrastructure, not a single model or batch configuration imposed on every test.

No implementation change is required at the current stage. This is a deferred maintainability and generality improvement, not an established failure of the existing tests.
