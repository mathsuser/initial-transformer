# From root directory, run the following command to execute the test:
# python -m pytest tests/test_training.py -v
# To be completed
from initial_transformer.model import *
from initial_transformer.config import ModelConfig, TrainingConfig
from initial_transformer.data import *
from initial_transformer.training import *
import torch
import math


# 1. setup a training case


def _make_training_case(): 
    torch.manual_seed(10)
    
    model_cfg = ModelConfig(vocab_size=30,d_model=16,n_heads=4,n_layers=2,
                                    d_ff=32,max_seq_len=12,dropout=0.01)
    
    model = DecoderOnlyTransformer(model_cfg)
    train_batches = [
        (torch.tensor([[0, 1], [2, 3]]), torch.tensor([[1, 2], [3, 4]])),
    ]
    val_batches = [
        (torch.tensor([[4, 5]]), torch.tensor([[5, 6]])),
    ]
    return train_batches, val_batches, model
    

def _train_case_model(num_steps=3, eval_every=1,log_every=1):
    train_batches, val_batches, model = _make_training_case()
    train_cfg = TrainingConfig(num_steps=num_steps, eval_every=eval_every,log_every=log_every)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Run training loop
    history = train_steps(
        model=model,
        train_loader=train_batches,
        optimizer=optimizer,
        num_steps=train_cfg.num_steps,
        val_loader=val_batches,
        log_every=train_cfg.log_every,
        eval_every=train_cfg.eval_every,
    )
    return history, model
    

def test_training_dynamics():
    train_batches, val_batches, model = _make_training_case()
    train_cfg = TrainingConfig(num_steps=3, eval_every=1, log_every=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # Pick a parameter (e.g., the first parameter or a specific named layer)
    param_name, param_tensor = next(model.named_parameters())
    # Record an independent snapshot before training
    before_param = param_tensor.detach().clone()

    history = train_steps(
        model=model,
        train_loader=train_batches,
        optimizer=optimizer,
        num_steps=train_cfg.num_steps,
        val_loader=val_batches,
        log_every=train_cfg.log_every,
        eval_every=train_cfg.eval_every,
    )
    assert not torch.equal(before_param, param_tensor), f"{param_name} did not update!"
    assert len(history["train_loss"]) == train_cfg.num_steps

    #2. Numerical stability during training
    assert all(math.isfinite(x) for x in history["train_loss"]), "train_loss history contains non-finite values!"
    assert all(math.isfinite(x) for x in history["grad_norm"]), "grad_norm contains non-finite values!"
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert torch.isfinite(param).all(), (
                f"Parameter '{name}' contains NaN or Inf values after training."
            )
    
    
    #3. Token counting
    tokens_seen = history["train_tokens_seen"]
    assert len(tokens_seen) == train_cfg.num_steps
    assert all(b > a for a, b in zip(tokens_seen[:-1], tokens_seen[1:])), (
            f"train_tokens_seen is not strictly increasing: {tokens_seen}"
        )
    assert(history["train_tokens_seen"][-1] == 12)
    assert all(
        (b - a) == tokens_seen[0] for a, b in zip(tokens_seen[:-1], tokens_seen[1:])
    ), f"Inconsistent token increments across steps: {tokens_seen}"

    # 

def test_scheduling_consistency():
    history, model = _train_case_model(num_steps=3, eval_every=2, log_every=1)

    assert len(history["val_loss"]) == 2
    assert history["val_steps"] == [2,3]
    assert history["grad_steps"] == [2,3]
    assert history["train_block_end_steps"] == [2,3]
    assert len(history["train_block_seconds"]) ==2
    assert history["val_tokens_seen"] == [8, 12]

