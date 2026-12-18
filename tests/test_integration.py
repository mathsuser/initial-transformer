
import math

import torch
from torch.utils.data import DataLoader

from initial_transformer.config import ModelConfig
from initial_transformer.data import NextTokenDataset
from initial_transformer.model import DecoderOnlyTransformer
from initial_transformer.training import train_steps
from initial_transformer.inference import generate
from training_helpers import make_empty_training_history


def test_end_to_end_training_and_inference():

    # 1. Reproducible experiment
    torch.manual_seed(42)

    # 2. Small controlled token sequence
    vocab_size = 8

    token_ids = torch.tensor(
        [0, 1, 2, 3, 4, 5, 6, 7] * 6,
        dtype=torch.long,
    )

    # 3. Construct shifted next-token datasets
    train_dataset = NextTokenDataset(
        token_ids[:32],
        context_length=4,
        stride=2,
    )

    val_dataset = NextTokenDataset(
        token_ids[32:],
        context_length=4,
        stride=2,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=2,
        shuffle=False,
    )

    # 4. Instantiate the real Transformer
    config = ModelConfig(
        vocab_size=vocab_size,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
        max_seq_len=4,
        dropout=0.0,
    )

    model = DecoderOnlyTransformer(config)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-2,
    )

    # Independent parameter snapshot before training
    parameters_before = [
        p.detach().clone()
        for p in model.parameters()
    ]

    # 5. Execute the actual training and validation workflow
    history = train_steps(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        num_steps=3,
        history=make_empty_training_history(),
        val_loader=val_loader,
        eval_every=2,
        log_every=3,
    )

    # 6. Verify training execution and numerical stability
    assert len(history["train_loss"]) == 3
    assert all(
        math.isfinite(loss)
        for loss in history["train_loss"]
    )

    # Validation occurs at step 2 and at the final step
    assert history["val_steps"] == [2, 3]
    assert len(history["val_loss"]) == 2
    assert all(
        math.isfinite(loss)
        for loss in history["val_loss"]
    )

    # 7. Verify that optimisation updated model parameters
    parameters_after = list(model.parameters())

    assert any(
        not torch.equal(before, after.detach())
        for before, after in zip(
            parameters_before,
            parameters_after,
        )
    )

    # 8. Generate tokens using the trained model
    prompt, _ = train_dataset[0]
    prompt = prompt.unsqueeze(0)  # Shape (1, 4)

    generated = generate(
        model=model,
        input_ids=prompt,
        max_new_tokens=5,
        greedy=True,
    )

    # 9. Verify autoregressive generation invariants

    # Original four tokens + five generated tokens
    assert generated.shape == (1, 9)

    # Generation must preserve the input prompt
    assert torch.equal(
        generated[:, :prompt.shape[1]],
        prompt,
    )

    # Every token must belong to the vocabulary
    assert generated.dtype == torch.long
    assert torch.all(generated >= 0)
    assert torch.all(generated < vocab_size)

    # Inference must restore the original training mode
    assert model.training is True
