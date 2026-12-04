from initial_transformer.tokenizer import tokenize_text, tokenizer
from initial_transformer.data import read_corpus, split_corpus, NextTokenDataset
from initial_transformer.config import ModelConfig, DataConfig, TrainingConfig, RuntimeConfig
from initial_transformer.model import DecoderOnlyTransformer
from initial_transformer.training import build_optimizer, train_steps
from initial_transformer.visualize import plot_training_history
from initial_transformer.monitoring import (
    cpu_memory_snapshot,
    reset_accelerator_peak_memory,
    accelerator_memory_snapshot,
    parameter_breakdown,
    estimate_transformer_flops,
    estimated_flops_per_second)
from pathlib import Path
from torch.utils.data import DataLoader, Subset
import torch
from dataclasses import asdict
import psutil
import os
import matplotlib.pyplot as plt
from torchinfo import summary



# 0. Resolve project root from the script location
project_root = Path(__file__).resolve().parent.parent

# Construct and resolve the corpus path
corpus_path = (project_root / "corpus" / "sample.txt").resolve()

# Verify existence before loading
if not corpus_path.is_file():
    raise FileNotFoundError(f"Corpus path not found: {corpus_path}")


# 1. Load the configuration parameters for the model, data, training, and runtime settings

model_config = ModelConfig(vocab_size=len(tokenizer))
data_config = DataConfig()
training_config = TrainingConfig()
runtime_config = RuntimeConfig(device="auto")

## Check the cross-configuration constraint
if data_config.context_length > model_config.max_seq_len:
    raise ValueError(
        "context_length cannot exceed max_seq_len"
    )

# 2. Read and preprocess the corpus - Build the training and validation datasets

text = "Subtokenization is micro-engineering! I love NLP 🚀."
print(f"Original text: {text}")


corpus = read_corpus(corpus_path)
print(f"Corpus read from {corpus_path}: {corpus[:50]}...")  # Print the first 50 characters of the corpus

train_corpus, val_corpus = split_corpus(corpus, train_fraction=data_config.train_fraction)


# 3. Tokenize the text


tokenized_train_output = tokenize_text(train_corpus)
tokenized_val_output = tokenize_text(val_corpus)

train_ids = tokenized_train_output["input_ids"]
val_ids = tokenized_val_output["input_ids"]
print(f"Tokenized train output: {train_ids[:10]}...")  # Print the first 10 token IDs of the training set
print(f"Tokenized validation output: {val_ids[:10]}...")  # Print the first 10 token IDs of the validation set



# 4. Build the pairs (input_ids, target_ids) for training and validation

train_dataset = NextTokenDataset(train_ids, context_length=data_config.context_length, stride=data_config.train_stride)

val_dataset = NextTokenDataset(val_ids, context_length=data_config.context_length, stride=data_config.val_stride)
print(f"Training dataset length: {len(train_dataset)}")
print(f"Validation dataset length: {len(val_dataset)}")

# 5. Construct a subset of train_dataset for train_eval loss calculation



## Number of training examples to evaluate
n_eval = min(256, len(train_dataset))

## Create a reproducible random generator
generator = torch.Generator().manual_seed(42) # Creates a random-number generator with a fixed seed, ensuring reproducible index selection.

## Randomly select indices
indices = torch.randperm( # Generates a random permutation of the integers from 0 to N-1.
    len(train_dataset),
    generator=generator
)[:n_eval].tolist() # Selects the first n_eval indices from that permutation. Since the permutation is random, this produces a random sample without replacement.

## Construct the subset
subset_train = Subset(train_dataset, indices)

# 6. Create DataLoaders for training and validation datasets

train_loader = DataLoader(train_dataset, batch_size=data_config.batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=data_config.batch_size, shuffle=False)

subset_train_loader = DataLoader(
    subset_train,
    batch_size=data_config.batch_size,
    shuffle=False
)

# 7. Instantiate the model, setup device and move model to device


torch.manual_seed(training_config.seed)

model = DecoderOnlyTransformer(model_config).to(runtime_config.device)
print(f"Model initialized with {model.parameter_count()} parameters.")

print("\n---Parameters breakdown---")
# After model initialization
summary(model, depth=4)

# 8. Initialize Adam AFTER device placement
optimizer = build_optimizer(
    model, training_config.optimizer_name, training_config.optimizer_kwargs
)



# 9. Configure training and performance monitoring



# Read the actual device from the model
device = next(model.parameters()).device

num_steps = training_config.num_steps
log_every = training_config.log_every
eval_every = training_config.eval_every

# Record initial CPU memory
process = psutil.Process(os.getpid())
rss_before_mib = cpu_memory_snapshot(process)


# Reset CUDA peak memory statistics
# resets the CUDA peak-memory counters before training so that the subsequent measurements refer to the training run.
# No equivament for mps device. They report current memory allocations, not historical peaks. They do not require resetting peak counters.

reset_accelerator_peak_memory(device)

# 10. Train the model WITH tracking

# 10.a Training


history = train_steps(
    model=model,
    train_loader=train_loader,
    optimizer=optimizer,
    num_steps=num_steps,
    val_loader=val_loader,
    subset_train_loader = subset_train_loader,
    log_every=log_every,
    eval_every=eval_every,
    max_val_batches=None
)



# Record final CPU memory
rss_after_mib = cpu_memory_snapshot(process) # Measuring process memory rss stands for resident set size


# Record the accelerator memory 
accelerator_memory = accelerator_memory_snapshot(device)



# 10.b Checkpointing

# Construct and resolve the checkpoint path



project_root = Path(__file__).resolve().parent.parent
ckpt = (project_root / "checkpoints" / "tiny_decoder.pt").resolve()

ckpt.parent.mkdir(parents=True, exist_ok=True)

torch.save(
    {
        "model_state": model.state_dict(),
        "model_config": asdict(model_config)
    },
    ckpt
)

# 11. Report training performance
# The current setup includes validation time in the reported training time.

# Training metrics
train_losses = history["train_loss"]
tokens_seen = history["train_tokens_seen"]
eval_train_losses = history["eval_train_loss"]
val_losses = history["val_loss"]

train_seconds = sum(history["train_block_seconds"])
val_seconds = sum(history["val_eval_seconds"])
eval_train_seconds = sum(history["eval_train_seconds"])
measured_seconds = train_seconds + val_seconds + eval_train_seconds

print("\n--- Training Performance ---")

print("\n--- Execution time ---")

print(f"Device: {device}")

# Execution durations
print(f"Total measured time: {measured_seconds:.2f} s")
print(f"Training time: {train_seconds:.3f} s")
print(f"Validation time: {val_seconds:.3f} s")
print(f"Training-subset evaluation time: {eval_train_seconds:.3f} s")

# Training-only throughput
print(f"Average training time/step: {train_seconds / num_steps:.3f} s")
print(f"Training steps/second: {num_steps / train_seconds:.2f}")
print(f"Training tokens/second: {tokens_seen[-1] / train_seconds:.2f}")



print("\n--- Training metrics ---")
print(f"\nInitial training loss: {train_losses[0]:.4f}")
print(f"Final training loss: {train_losses[-1]:.4f}")
print(f"Total training token positions: {tokens_seen[-1]:,}")
print(f"Final validation loss: {val_losses[-1]:.4f}")
print(f"Final training-evaluation loss: {eval_train_losses[-1]:.4f}")



# CPU memory
print(f"\nCPU RSS before: {rss_before_mib :.1f} MiB")
print(f"CPU RSS after: {rss_after_mib :.1f} MiB")



# 12. Report accelerator memory

for metric, value in accelerator_memory.items():
    print(f"{metric}: {value:.1f} MiB")

# 13. Report validation history

print("\n--- Validation History ---")

grad_norm_by_step = dict(zip(history["grad_steps"], history["grad_norm"]))

for step, tokens, val_loss, train_eval_loss, val_perplexity in zip(
    history["val_steps"],
    history["val_tokens_seen"],
    history["val_loss"],
    history["eval_train_loss"],
    history["val_perplexity"],
):
    grad_norm = grad_norm_by_step.get(step)
    grad_norm_text = f"{grad_norm:.4f}" if grad_norm is not None else "N/A"
    print(
        f"Step {step:>4} | "
        f"Tokens seen: {tokens:>8,} | "
        f"Eval-train loss: {train_eval_loss:.4f} | "
        f"Validation loss: {val_loss:.4f} | "
        f"Validation perplexity: {val_perplexity:.4f} | "
        f"Gradient norm: {grad_norm_text}"
    )

# 14. Report parameter breakdown

print("\n--- Model parameters breakdown---")
print(parameter_breakdown(model))


# 15. Estimate FLOPs and computational workload
flops = estimate_transformer_flops(
    model,
    batch_size=1,
    seq_len=data_config.context_length,
)

# Number of training sequences processed, including repeated sequences
total_tokens = tokens_seen[-1]
T = data_config.context_length

if total_tokens % T != 0:
    raise ValueError("Training token count is not divisible by context length.")

total_sequences = total_tokens // T

# Total estimated training arithmetic
total_training_flops = (
    flops["training_step_estimate"] * total_sequences
)

# Effective compute throughput
flops_per_second = estimated_flops_per_second(
    total_training_flops,
    train_seconds,
)

print("\n--- Computational workload ---")

print(f"Forward FLOPs per sequence: {flops['forward_total']:.3e}")
print(f"Total estimated training FLOPs: {total_training_flops:.3e}")
print(f"Estimated achieved TFLOP/s: {flops_per_second / 1e12:.3f}")


# 16. Plot training history

fig = plot_training_history(history)


figure = (project_root / "artifacts" / "training_metrics.png").resolve()

figure.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(figure)
plt.close(fig)
print(f"Figure saved to: {figure}")
