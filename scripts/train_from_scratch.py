
from initial_transformer.tokenizer import tokenize_text, decode_tokens, tokenizer
from initial_transformer.data import read_corpus, split_corpus, NextTokenDataset
from initial_transformer.config import ModelConfig, DataConfig, TrainingConfig, RuntimeConfig
from initial_transformer.model import DecoderOnlyTransformer
from initial_transformer.training import train_steps
from initial_transformer.inference import generate
from torch.utils.data import DataLoader 
import torch.optim as optim
import torch
import time
import psutil
import os




# 0. Load the configuration parameters for the model, data, training, and runtime settings

model_config = ModelConfig(vocab_size=len(tokenizer))
data_config = DataConfig()
training_config = TrainingConfig()
runtime_config = RuntimeConfig(device="mps")

## Check the cross-configuration constraint
if data_config.context_length > model_config.max_seq_len:
    raise ValueError(
        "context_length cannot exceed max_seq_len"
    )

# 1. Read and preprocess the corpus - Build the training and validation datasets

text = "Subtokenization is micro-engineering! I love NLP 🚀."
print(f"Original text: {text}")

corpus_path = "corpus/sample.txt"
corpus = read_corpus(corpus_path)
print(f"Corpus read from {corpus_path}: {corpus[:50]}...")  # Print the first 50 characters of the corpus

train_corpus, val_corpus = split_corpus(corpus, train_fraction=data_config.train_fraction)


# 2. Tokenize the text


tokenized_train_output = tokenize_text(train_corpus)
tokenized_val_output = tokenize_text(val_corpus)

train_ids = tokenized_train_output["input_ids"]
val_ids = tokenized_val_output["input_ids"]
print(f"Tokenized train output: {train_ids[:10]}...")  # Print the first 10 token IDs of the training set
print(f"Tokenized validation output: {val_ids[:10]}...")  # Print the first 10 token IDs of the validation set



# 3. Build the Build the pairs (input_ids, target_ids) for training and validation : the training examples

train_dataset = NextTokenDataset(train_ids, context_length=data_config.context_length, stride=data_config.train_stride)

val_dataset = NextTokenDataset(val_ids, context_length=data_config.context_length, stride=data_config.val_stride)
print(f"Training dataset length: {len(train_dataset)}")
print(f"Validation dataset length: {len(val_dataset)}")

# 4. Create DataLoaders for training and validation datasets

train_loader = DataLoader(train_dataset, batch_size=data_config.batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=data_config.batch_size, shuffle=False)

# 5. Instantiate the model, setup device and move model to device 


torch.manual_seed(training_config.seed)

model = DecoderOnlyTransformer(model_config).to(runtime_config.device)
print(f"Model initialized with {model.parameter_count()} parameters.")

# 6. Initialize Adam AFTER device placement
optimizer = optim.Adam(model.parameters(), lr=training_config.learning_rate)



# 7. Configure training and performance monitoring

process = psutil.Process(os.getpid())

# Read the actual device from the model
device = next(model.parameters()).device

num_steps = training_config.num_steps
log_every = 10
eval_every = 50

# Record initial CPU memory
rss_before = process.memory_info().rss

# Synchronize accelerator before starting the timer
if device.type == "cuda":
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

elif device.type == "mps":
    torch.mps.synchronize()


# 8. Train the model WITH tracking

start = time.perf_counter()

history = train_steps(
    model=model,
    loader=train_loader,
    optimizer=optimizer,
    num_steps=num_steps,
    val_loader=val_loader,
    log_every=log_every,
    eval_every=eval_every,
    max_val_batches=None
)


# 9. Synchronize accelerator before stopping the timer

if device.type == "cuda":
    torch.cuda.synchronize(device)

elif device.type == "mps":
    torch.mps.synchronize()

elapsed = time.perf_counter() - start

# Record final CPU memory
rss_after = process.memory_info().rss # Measuring process memory rss stands for resident set size



# 10. Report training performance
# The current setup includes validation time in the reported training time.

print("\n--- Training Performance ---")

print(f"Device: {device}")
print(f"Total runtime: {elapsed:.2f} s")
print(f"Average runtime/step: {elapsed / num_steps:.3f} s")
print(f"Steps/second: {num_steps / elapsed:.2f}")

# Training metrics
train_losses = history["train_loss"]
tokens_seen = history["train_tokens_seen"]

print(f"\nInitial training loss: {train_losses[0]:.4f}")
print(f"Final training loss: {train_losses[-1]:.4f}")
print(f"Total training token positions: {tokens_seen[-1]:,}")

print(
    f"Training token positions/second: "
    f"{tokens_seen[-1] / elapsed:.2f}"
)

# CPU memory
print(f"\nCPU RSS before: {rss_before / 2**20:.1f} MiB")
print(f"CPU RSS after: {rss_after / 2**20:.1f} MiB")


# 11. Report accelerator memory

if device.type == "cuda":
    print(
        f"Peak GPU allocated: "
        f"{torch.cuda.max_memory_allocated(device) / 2**20:.1f} MiB"
    )
    print(
        f"Peak GPU reserved: "
        f"{torch.cuda.max_memory_reserved(device) / 2**20:.1f} MiB"
    )

elif device.type == "mps":
    print(
        f"MPS tensor memory: "
        f"{torch.mps.current_allocated_memory() / 2**20:.1f} MiB"
    )
    print(
        f"MPS driver memory: "
        f"{torch.mps.driver_allocated_memory() / 2**20:.1f} MiB"
    )


# 12. Report validation history

print("\n--- Validation History ---")

for step, tokens, loss in zip(
    history["val_steps"],
    history["val_tokens_seen"],
    history["val_loss"]
):
    print(
        f"Step {step:>4} | "
        f"Tokens seen: {tokens:>8,} | "
        f"Validation loss: {loss:.4f}"
    )


# 13. Inference

# 13.a Choose a test prompt

test_prompt = "Paris is the capital of "
# 13.b Convert prompt into tokens using the tokeniser
prompt_ids = tokenize_text(test_prompt)["input_ids"]
if not prompt_ids:
    prompt_ids = [tokenizer.bos_token_id]
ids = torch.tensor([prompt_ids], dtype=torch.long)

# 13.c  Move input to the same device as the model
device = next(model.parameters()).device
ids = ids.to(device)

# 13.d Inference using temperature sampling
output = generate(model, ids, max_new_tokens=3, temperature=0.5)
print("sample:", repr(decode_tokens(output[0].tolist())))