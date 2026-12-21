
# Scope
The test suite described in this document concern the set of tests that have been chosen in order to establish the correctness of the training workflow. 

- The test_config tests cover basic configuration behaviour.
- The test_tokenizer cover the tokenizer behaviour.
- The test_data establishes the correctness of the Dataset pairs corresponding to next-token prediction
- The test_component establishes the correctness of each component of the decoder only transformer. More precisely: 
    1. The causal attention test establishes that earlier token outputs must not depend on future token inputs;
    2. The Attention weights test establishes that Allowed attention probabilities sum to one;
    3. The Decoder output shape ensures that (B,T,D) input produces (B,T,D) output;
- The test_model covers the correctness of the end-to-end workflow of the Transformer. It includes:    
    1. The Language-model logits ensures that Shape must equal (B,T,V);
    2. The overarching causal attention test to verify causal attention mask works properly so future tokens cannot leak information backward into earlier tokens;
    3. The gradients and loss computation to verify that the model does nto produce None or Infinite gradients.
- The test_training tests cover the behaviour behavior of the training process. They include: 
    1. Backpropagation test to check that  Expected trainable parameters receive gradients;
    2. Optimizer update test to check that at least one trainable parameter changes after an Adam step;
    3. Evaluatrion test to check that validation does not update parameters and restores training mode;
    4. Loss aggregation test ti check that Validation loss is correctly weighted by target-token counts
- The test_training suite aims at establishing the correct behaviour of the training workflow. It includes: 
    1. tests for the numerical stability during training;
    2. tests for the correctness of the optimisation procedure;
    3. Token counting;
    4. tests to establish the consistency of the scheduling;
    5. tests evaluating the correctness of evaluate behavior namely device consistency, Parameter invariance during evaluation, evaluation behaviour and evaluation loss correctness;
    6. Gradient clipping test to check that an oversized global gradient norm is reduced to the configured limit and that the SGD update norm equals the learning rate times the clipped gradient norm;
    7. Learning-rate scheduling test to check that the recorded rates, training losses and final parameters match an independent SGD run using one batch per optimiser step.

- The test_main tests cover the CLI parsing and configuration override behaviour. They include:
    1. CLI parsing tests to check default values, valid arguments, resume-mode requirements, rejected resume overrides, JSON and numerical argument types, and expected error messages;
    2. Configuration validation tests to check the required sections, section types, and acceptance of a `None` scheduler;
    3. Override tests to verify that omitted arguments preserve the YAML configuration, explicit values replace it, and optimizer options merge while retaining unspecified keys;
    4. Scheduler tests to check activation defaults replace YAML scheduler values, explicit scheduler settings are applied, enable and disable modes behave as expected, and invalid scheduler arguments are rejected.

- The test_checkpointing tests cover the behaviour of resumable and best-model checkpoint managers. They include:
    1. Checkpoint manager creation tests to check that the configured model, optimiser, data loader, history and retention settings are kept;
    2. Saving frequency and retention tests to verify that checkpoints are saved only at the configured steps and that only the latest `keep_last_k` checkpoints remain;
    3. Checkpoint restoration test to check that model and optimiser states, data-loader state, RNG states, training history, learning-rate schedule and best-model tracking are restored after the live states are modified;
    4. Incompatible checkpoint state tests to verify that inconsistent histories, device configurations and learning-rate schedules produce the expected error messages;
    5. Save failure test to verify that an existing valid checkpoint is preserved when writing a new checkpoint fails;
    6. Best-model checkpoint tests to check that the first and improved validation losses are saved, model and optimiser states match, and equal or worse validation losses do not replace the current best checkpoint.

- The test_lr_schedule tests cover the correctness of learning-rate schedules. They include:
    1. Decay policy tests to check that constant, exponential, linear, polynomial and cosine schedules produce the expected rates at each step without warm-up;
    2. Warm-up test to check the transition from linear warm-up to constant and linear decay;
    3. Validation tests to check that invalid scheduler configurations, out-of-range steps and invalid external schedules are rejected.

- The test_monitoring tests the framework that measures model size, computational workload, execution time, memory consumption and training dynamics for the decoder-only Transformer. It includes:
    1. Timing correctness tests that check that training, validation and training-subset evaluation durations are non-negative, recorded at the correct steps, and kept separate;
    2. Logging frequency test establishing the correctness of the console logging frequency and the independence of training metrics and logging frequency;
    3. device synchronisation test to make sure the synchornize_device module is invoked at the required timing boundaries so asynchronous accelerator work is completed before elapsed time is recorded;
    4. CPU memory snapshot test verifying that process RSS is converted from bytes to MiB and that invalid process arguments are rejected;
    5. Accelerator memory snapshot test verifying CPU, CUDA, and MPS memory reporting, CUDA peak-memory counter resets, and rejection of unsupported devices;
    6. FLOP and FLOP per s estimators tests and parameter breakdown tests to test the correctness of the operations; 
    7. Gradient-accumulation tests verify default behavior and non-default cases: token-weighted unequal micro-batches, incomplete windows, iterator restart, and failure handling;
    8. Parameter grouping test verifying that every model parameter belongs to the correct group and appears exactly once;
    9. Model-agnostic monitoring regression test checking that training completes two steps without parameter groups, records global gradient norms before and after clipping at both steps, and leaves all three block-wise histories empty;
    10. Block-wise gradient test using known gradients to verify the parameter count, total gradient norm and scaled gradient norm, and checking that parameters and groups without gradients are skipped.

- The test_inference tests cover the inference behaviour implemented in this project. It includes
    1. Greedy decoding testing that verifies that generation selects the highest-probability token at each step;
    2. Stochastic sampling and reproducibility test that verifies sampling behaviour and reproducibility with a fixed seed;
    3. Top-k filtering testing that verifies that generated tokens are restricted to the permitted candidates;
    4. Context-window handling test that verifies that generation respects max_seq_len;
    5. EOS termination test that verifies that generation stops when the end-of-sequence token is produced;
    6. Model-mode preservation testing that verifies that inference disables gradient tracking and restores the original model mode.
- The test_visualize tests the correctness of training-history plots, step alignment, optional metrics, and input validation.
- The test_integration tests the actual Transformer, not a controlled fake model. The test uses a small token-ID dataset and verifies the complete dataset → training → validation → autoregressive generation cycle.
