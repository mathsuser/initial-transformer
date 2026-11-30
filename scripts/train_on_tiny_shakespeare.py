"""
This script copies the same workflow used in train_from_scratch.py script to train a nano LLM on Shakespeare dataset. 

The first part is an EDA for the dataset followed by a line-level contiguous splitting.

"""

from pathlib import Path
from collections import Counter
from collections.abc import Sequence
import random
from typing import Literal
import json
from initial_transformer.tokenizer import tokenize_text, tokenizer
import pandas as pd
from initial_transformer.data import read_corpus, NextTokenDataset
from initial_transformer.config import (
    ModelConfig,
    DataConfig,
    TrainingConfig,
    RuntimeConfig,
)
from initial_transformer.model import DecoderOnlyTransformer
from initial_transformer.training import train_steps
from initial_transformer.visualize import plot_training_history
from initial_transformer.monitoring import (
    cpu_memory_snapshot,
    reset_accelerator_peak_memory,
    accelerator_memory_snapshot,
    parameter_breakdown,
    estimate_transformer_flops,
    estimated_flops_per_second)
from torch.utils.data import DataLoader, Subset
import torch.optim as optim
import torch
from dataclasses import asdict
import psutil
import os
import matplotlib.pyplot as plt
from torchinfo import summary



# Utils and Helpers (to put later in a specific module)

def _number_of_empty_lines(corpus: str):
    lines = corpus.splitlines()
    n = 0

    for line in lines:
        if not line.strip():
            n+=1
    return n        

def _get_lines_record(corpus: str) -> dict[int, dict[str, bool | str]]:
    lines = corpus.splitlines()
    lines_record = {}
    for i, line in enumerate(lines):
        lines_record[i] = {"is_empty": not line.strip(),
                           "text": line.rstrip("\n"), }

    return lines_record    

def _plot_histogram_characters(
    char_counts: Sequence[tuple[str, int]],
    title: str = "Top 20 Characters",
    output_path: str | Path | None = None,
    show: bool = False,
) -> None:
    if not char_counts:
            print("No data to plot.")
            return
    
    chars, freqs = zip(*char_counts)
    labels = [repr(c) if c.isspace() else c for c in chars]

    
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, freqs, color="skyblue", edgecolor="black")
    ax.set_xlabel("Characters")
    ax.set_ylabel("Frequency")
    ax.set_title(title)

    # Save artifact BEFORE calling plt.show()
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    # Free memory so multiple calls don't overlap or leak RAM
    plt.close(fig)


def _get_line_info(line_index: int, lines_record: dict[int, dict[str, bool | str]]):
    if line_index not in lines_record:
        raise ValueError(f"Line index {line_index} was not found in lines_record.")
    info = {}

    for index in range(line_index - 2, line_index + 3):
        if index in lines_record:
            info[index] = lines_record[index]["text"]    

    return info


# 0. Resolve project root and corpus path from the script location
project_root = Path(__file__).resolve().parent.parent

corpus_path = project_root / "corpus" / "raw" / "tiny_shakespeare.txt"

if not corpus_path.is_file():
    raise FileNotFoundError(f"Corpus path  for Tiny Shakespeare not found: {corpus_path}")

# set the output path for artifacts:
output_repo = project_root / "artifacts" / "tiny-shakespeare"
output_repo.mkdir(parents=True, exist_ok=True)
output_path = output_repo / "char_distribution.png"



# 1. Read the corpus for EDA: 
corpus = read_corpus(corpus_path)

# 2. Exploratory Data Analysis (EDA)

corpus_lines = corpus.splitlines()
print(type(corpus_lines))

print("--- Summary of the EDA (Tiny Shakespeare dataset) ---\n")
print(f"corpus path: {corpus_path}.")
print(f"Number of corpus characters: {len(corpus)}")
print(f"Number of corpus lines: {len(corpus_lines)}")
print(f"Number of corpus words: {len(corpus.split())}")
print(f"Number of unique characters: {len(set(corpus))}")
print(f"Number of unique words: {len(set(corpus.split()))}")
print(f"Number of empty lines: {_number_of_empty_lines(corpus)}") 
print()
print(f"Set of unique characters: {set(corpus)}")
print()   
print(f"first min(10, max_corpus_lines) lines of the corpus:")
first_lines = min(10, len(corpus_lines))
for i in range(first_lines):
    print(corpus_lines[i])
print()
top_20_characters = Counter(corpus).most_common(20)
print(f"Top 20 characters in the corpus:\n {top_20_characters}")
_plot_histogram_characters(char_counts = top_20_characters, output_path=output_path)
print(f"Histogram of top 20 characters saved to {output_path}")


# 3. Structural analysis of empty lines

# get get the indices of empty lines
lines_record = _get_lines_record(corpus=corpus)

empty_lines_indices = [index for index, info in lines_record.items() if info.get("is_empty")]

print(f"first 10 indices of empty lines: {empty_lines_indices[:10]}")

n_to_select = min(50, len(empty_lines_indices))

selected = random.Random(42).sample(empty_lines_indices,n_to_select)

print(selected)



empty_lines_info = {
    index: _get_line_info(index, lines_record)
    for index in selected
}
json_path = output_repo / "selected_empty_lines.json"
with json_path.open("w", encoding="utf-8") as file:
    json.dump(
        {"empty_lines": empty_lines_info},
        file,
        ensure_ascii=False,
        indent=2,
    )


# 4. Contiguous Splitting of the dataset




def contiguous_splitting(corpus: str, train_fraction: float = 0.8, splitting_method: Literal["character-level", "line-level"] = "character-level"): 

    """
    takes a preprocessed corpus and a training fraction between 0 nd 1, 
    returns train data set as train_fraction of the corpus, 
    validation set and testing set as (1- train_fraction)/ 2 fraction of the corpus.
    
    The method supports both character-level contiguous splitting, and  line-level splitting

    In the former, the train dataset is built using train_fraction of the characters of the corpus.
    In the latter, the train dataset is built using train_fraction of the lines of the corpus.

    
    
    """
    if train_fraction > 1 or train_fraction < 0:
        raise ValueError(f"{train_fraction} must be between 0 and 1.")

    test_fraction = (1 - train_fraction)/2  # also validation fraction

    if splitting_method == "character-level": 

        cut_train = int(len(corpus) * train_fraction)
        cut_test =  int(len(corpus) * test_fraction) # also cut_validation 

        train_set = corpus[:cut_train]
        validation_set =  corpus[cut_train:cut_train+cut_test]
        test_set = corpus[cut_train+cut_test:]

    else: 

        # get the lines 
        corpus_lines = corpus.splitlines(keepends=True)
       
        # Slice the list of lines
        cut_train = int(len(corpus_lines) * train_fraction)
        cut_test =  int(len(corpus_lines) * test_fraction) # also cut_validation 
        train_lines = corpus_lines[:cut_train]
        validation_lines =  corpus_lines[cut_train:cut_train+cut_test]
        test_lines = corpus_lines[cut_train+cut_test:] 

        train_set = "".join(train_lines)
        validation_set = "".join(validation_lines)
        test_set = "".join(test_lines)

    return train_set, validation_set, test_set

data_config = DataConfig(
    train_fraction=0.8,
    context_length=128,
    train_stride=128,
    val_stride=128,
    batch_size=8,
)


train_set, validation_set, test_set = contiguous_splitting(corpus=corpus, train_fraction=data_config.train_fraction, splitting_method= "line-level")

print(len(train_set), len(validation_set), len(test_set))
assert len(corpus) == (len(train_set)+len(validation_set)+len(test_set))



# 5. tokenization of the train, validation and test sets

train_tokenized = tokenize_text(train_set)
validation_tokenized = tokenize_text(validation_set)
test_tokenized = tokenize_text(test_set)

train_ids = train_tokenized["input_ids"]
validation_ids = validation_tokenized["input_ids"]
test_ids = test_tokenized["input_ids"]


splits = {
    "Training": (train_set, train_ids),
    "Validation": (validation_set, validation_ids),
    "Test": (test_set, test_ids),
}


summary_tokens = {
    name: {
        "Number of characters": len(text),
        "Number of tokens": len(ids),
        "Number of distinct token IDs": len(set(ids)),
        "Characters per token": len(text) / len(ids) if ids else None,
        "Minimum token ID": min(ids) if ids else None,
        "Maximum token ID": max(ids) if ids else None,
    }
    for name, (text, ids) in splits.items()
}


summary_df = pd.DataFrame.from_dict(summary_tokens, orient= "index").T

tokenisation_summary_path = output_repo / "tokenisation_summary.csv"
summary_df.to_csv(tokenisation_summary_path)
print(summary_df)
print(f"Tokenisation summary saved to {tokenisation_summary_path}")


# 6. Configure model, training, and runtime parameters:

model_config = ModelConfig(
    vocab_size=len(tokenizer),
    d_model=128,
    n_heads=4,
    n_layers=2,
    d_ff=512,
    max_seq_len=128,
    dropout=0.1,
)

training_config = TrainingConfig(
    learning_rate=0.001,
    num_steps=1000,  # Provisional value pending calibration.
    seed=42,
)
runtime_config = RuntimeConfig(device="auto")

## Check the cross-configuration constraint
if data_config.context_length > model_config.max_seq_len:
    raise ValueError(
        "context_length cannot exceed max_seq_len"
    )



# 7. Build the pairs (input_ids, target_ids) for training and validation

train_dataset = NextTokenDataset(train_ids, context_length=data_config.context_length, stride=data_config.train_stride)
validation_dataset = NextTokenDataset(validation_ids, context_length=data_config.context_length, stride=data_config.val_stride)
test_dataset = NextTokenDataset(test_ids, context_length=data_config.context_length, stride=data_config.val_stride)
print(f"Training dataset length: {len(train_dataset)}")
print(f"Validation dataset length: {len(validation_dataset)}")
print(f"Test dataset length: {len(test_dataset)}")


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




# 8. Create DataLoaders for training, validation, test, and training-subset datasets

train_loader = DataLoader(train_dataset, batch_size=data_config.batch_size, shuffle=True)
validation_loader = DataLoader(validation_dataset, batch_size=data_config.batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=data_config.batch_size, shuffle=False)

subset_train_loader = DataLoader(
    subset_train,
    batch_size=data_config.batch_size,
    shuffle=False
)

# 9. Instantiate the model, setup device and move model to device


torch.manual_seed(training_config.seed)

model = DecoderOnlyTransformer(model_config).to(runtime_config.device)
print(f"Model initialized with {model.parameter_count()} parameters.")

print("\n---Parameters breakdown---")
# After model initialization
summary(model, depth=4)

# 10. Initialize Adam AFTER device placement
optimizer = optim.Adam(model.parameters(), lr=training_config.learning_rate)



# 11. Configure training and performance monitoring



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
# MPS reports current memory allocations rather than historical peaks, so there are no peak counters to reset.

reset_accelerator_peak_memory(device)

# 12. Train the model WITH tracking

# 12.a Training


history = train_steps(
    model=model,
    train_loader=train_loader,
    optimizer=optimizer,
    num_steps=num_steps,
    val_loader=validation_loader,
    subset_train_loader = subset_train_loader,
    log_every=log_every,
    eval_every=eval_every,
    max_val_batches=None
)



# Record final CPU memory
rss_after_mib = cpu_memory_snapshot(process) # Measuring process memory rss stands for resident set size


# Record the accelerator memory 
accelerator_memory = accelerator_memory_snapshot(device)



# 12.b Checkpointing

# Construct and resolve the checkpoint path



project_root = Path(__file__).resolve().parent.parent
ckpt = (project_root / "checkpoints" / "tiny_decoder_shakespeare.pt").resolve()

ckpt.parent.mkdir(parents=True, exist_ok=True)

torch.save(
    {
        "model_state": model.state_dict(),
        "model_config": asdict(model_config)
    },
    ckpt
)

# 13. Report training performance
# Training, validation, and subset-evaluation durations are reported separately.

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



# 14. Report accelerator memory

for metric, value in accelerator_memory.items():
    print(f"{metric}: {value:.1f} MiB")

# 15. Report validation history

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

# 16. Report parameter breakdown

print("\n--- Model parameters breakdown---")
print(parameter_breakdown(model))


# 17. Estimate FLOPs and computational workload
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


# 18. Plot training history

fig = plot_training_history(history)


figure = (project_root / "artifacts" / "training_metrics_shakespeare.png").resolve()

figure.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(figure)
plt.close(fig)
print(f"Figure saved to: {figure}")
