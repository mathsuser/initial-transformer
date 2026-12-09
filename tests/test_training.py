# From root directory, run the following command to execute the test:
# python -m pytest tests/test_training.py -v

from initial_transformer.model import *
from initial_transformer.config import ModelConfig, TrainingConfig
from initial_transformer.data import *
from initial_transformer.training import *
import torch
import math
import pytest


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
    (torch.tensor([[4, 5], [6, 7]]),
     torch.tensor([[5, 6], [7, 8]])),

    (torch.tensor([[8, 9]]),
     torch.tensor([[9, 10]])),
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
    history, _ = _train_case_model(num_steps=3, eval_every=2, log_every=1)

    assert len(history["val_loss"]) == 2
    assert history["val_steps"] == [2,3]
    assert history["grad_steps"] == [2,3]
    assert history["train_block_end_steps"] == [2,3]
    assert len(history["train_block_seconds"]) ==2
    assert history["val_tokens_seen"] == [8, 12]

def test_training_evaluation():
    _, val_batches, model = _make_training_case()

    # 1. Parameter invariance during evaluation
    before_params = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
    }

    was_training = model.training

    # 2. Evaluation mode isolation
    # Observe model mode and gradient tracking DURING forward passes
    observed_states = []

    def check_evaluation_mode(module, inputs):
        observed_states.append(
            (module.training, torch.is_grad_enabled())
        )

    hook = model.register_forward_pre_hook(check_evaluation_mode)

    try:
        val_loss = evaluate(model, val_batches)
    finally:
        hook.remove()

    # Evaluation must disable training mode and gradient tracking
    assert len(observed_states) == len(val_batches)
    assert all(
        not training and not grad_enabled
        for training, grad_enabled in observed_states
    )

    # Original training mode must be restored
    assert model.training is was_training

    # Model parameters must remain unchanged
    for name, param in model.named_parameters():
        assert torch.equal(before_params[name], param), (
            f"Parameter '{name}' changed during evaluation."
        )

    # 3. Evaluation loss correctness
    import torch.nn.functional as F

    model.eval()

    with torch.no_grad():
        logits_1, _ = model(val_batches[0][0])
        logits_2, _ = model(val_batches[1][0])

        logits = torch.cat([logits_1, logits_2], dim=0)
        targets = torch.cat([
            val_batches[0][1],
            val_batches[1][1]
        ], dim=0)

        reference_loss = F.cross_entropy(
            logits.reshape(-1, model.config.vocab_size),
            targets.reshape(-1)
        ).item()

    model.train(was_training)

    assert math.isclose(
        val_loss,
        reference_loss,
        rel_tol=1e-6,
        abs_tol=1e-6
    )
        

def test_evaluation_device_consistency():
    _, val_batches, model = _make_training_case()

    # 1. Select an available accelerator
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        pytest.skip("No accelerator available for cross-device testing.")

    # 2. Move the model to the accelerator
    # Keep validation batches on CPU to test automatic transfer
    model = model.to(device)

    assert val_batches[0][0].device.type == "cpu"
    assert next(model.parameters()).device.type == device.type

    # 3. Evaluate using CPU batches and an accelerator model
    val_loss = evaluate(model, val_batches)

    # 4. Verify evaluation completed with a valid loss
    assert math.isfinite(val_loss)   



class ControlledModel(nn.Module):
    def __init__(self, vocab_size=5, d_ff = 1):
        super().__init__()

        self.vocab_size = vocab_size
        self.d_ff = d_ff
        self.embedding = nn.Embedding(vocab_size, d_ff)
        self.logit_layer = nn.Linear(d_ff, vocab_size)

    def forward(self, input_ids, targets=None):
        B, T = input_ids.shape
        # Construct logits for every position: (B, T, V)
        hidden = self.embedding(input_ids)  # (B, T, d_ff)
        logits = self.logit_layer(hidden)   # (B, T, vocab_size)
        loss = torch.tensor(float("inf"), device=input_ids.device)

        return logits, loss


class ControlledModel_1(nn.Module):
    def __init__(self, vocab_size=5, d_ff = 1):
        super().__init__()

        self.vocab_size = vocab_size
        self.d_ff = d_ff
        self.embedding = nn.Embedding(vocab_size, d_ff)
        self.logit_layer = nn.Linear(d_ff, vocab_size)

    def forward(self, input_ids, targets=None):
        B, T = input_ids.shape
        # Construct logits for every position: (B, T, V)
        hidden = self.embedding(input_ids)  # (B, T, d_ff)
        logits = self.logit_layer(hidden)   # (B, T, vocab_size)
        loss = logits.square().mean()
        return logits, loss

def test_gradient_accumulation_default_behavior():
    torch.manual_seed(23)
    model = ControlledModel_1(vocab_size=12)
    import copy
    model_ref = copy.deepcopy(model)
    model_train = copy.deepcopy(model)
    input_ids = torch.tensor([
        [0, 1, 2],
        [2, 3, 4]
        ])
    # (x, y) pairs; x and y must have the same shape
    train_batches = [
            (torch.tensor([[0, 1], [2, 3]]), torch.tensor([[1, 2], [3, 4]])),
            
            
            (torch.tensor([[4, 5], [6, 7]]), torch.tensor([[5, 6], [7, 8]])),
                 
            (torch.tensor([[8, 9]]), torch.tensor([[9, 10]]))
        ]
    train_cfg = TrainingConfig(num_steps=2, eval_every=1,log_every=1)
    optimizer_ref = torch.optim.SGD(model_ref.parameters(), lr=1)
    optimizer_train = torch.optim.SGD(model_train.parameters(), lr=1)
    

    # train the model using train_steps: 
    history = train_steps(
                    model=model_train,
                    train_loader=train_batches,
                    optimizer=optimizer_train,
                    num_steps=train_cfg.num_steps,
                    log_every=train_cfg.log_every,
                    eval_every=None,
                )
    
    print(history)
    # calculate expected values independently using model_reference

    ref_loss = []
    theta_ref = []
    grad_ref = []

    for x, y in train_batches[:2]:
        theta_ref.append({
    name: param.detach().clone()
    for name, param in model_ref.named_parameters()
    })
        model_ref.zero_grad(set_to_none=True)
        _, loss = model_ref(x)  # ControlledModel_1's toy loss uses x
        ref_loss.append(loss.detach().item())
        loss.backward()
        grad_ref.append({
            name: param.grad.detach().clone()
            for name, param in model_ref.named_parameters()
        } )
        optimizer_ref.step()

    assert history["train_loss"] == pytest.approx(ref_loss, rel=1e-6, abs=1e-6) #compare both losses
    
    # get thetas and gradients at the end of training
    theta_2_ref = {name: param.detach().clone()
                     for name, param in model_ref.named_parameters()}
    theta_2_train = {name: param.detach().clone()
                         for name, param in model_train.named_parameters()}

    
    grad_2_ref = {
            name: param.grad.detach().clone()
            for name, param in model_ref.named_parameters()
        }
    
    grad_2_train = {
                name: param.grad.detach().clone()
                for name, param in model_train.named_parameters()
            }
    assert grad_2_ref.keys() == grad_2_train.keys()

    for name in grad_2_ref:
        torch.testing.assert_close(
            grad_2_ref[name],
            grad_2_train[name],
            rtol=1e-6,
            atol=1e-6,
        )

    for name in theta_2_ref:
            torch.testing.assert_close(
                theta_2_ref[name],
                theta_2_train[name],
                rtol=1e-6,
                atol=1e-6,
            )    

        



def test_infinite_loss_behavior_naive():
    model = ControlledModel()
    input_ids = torch.tensor([
    [0, 1, 2],
    [2, 3, 4]
    ])
    train_batches = [
        (torch.tensor([[0, 1], [2, 3]]), torch.tensor([[1, 2], [3, 4]])),
    ]
    val_batches = [
    (torch.tensor([[4, 5], [6, 7]]),
     torch.tensor([[5, 6], [7, 8]])),

    (torch.tensor([[8, 9]]),
     torch.tensor([[9, 10]])),
    ]    
    logits,loss = model(input_ids)
    train_cfg = TrainingConfig(num_steps=3, eval_every=2,log_every=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        
    with pytest.raises(ValueError, match=f"Loss is NaN or Inf at step 1."):
        train_steps(
            model=model,
            train_loader=train_batches,
            optimizer=optimizer,
            num_steps=train_cfg.num_steps,
            val_loader=val_batches,
            log_every=train_cfg.log_every,
            eval_every=None,
        )
# Test to be made robust later to not include the ValueError behavior from params grouping. 
def test_infinite_loss_behavior(monkeypatch):
    train_batches, val_batches, model = _make_training_case()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def fake_forward(input_ids, targets=None, key_padding_mask=None):
        logits = torch.zeros(
            (*input_ids.shape, model.config.vocab_size),
            device=input_ids.device,
        )
        loss = torch.full((), float("inf"), device=input_ids.device)
        return logits, loss
    monkeypatch.setattr(model, "forward", fake_forward)
    with pytest.raises(ValueError, match="Loss is NaN or Inf at step 1"):
        train_steps(
            model=model,
            train_loader=train_batches,
            optimizer=optimizer,
            num_steps=1,
            eval_every=None,
        )


def test_evaluate_no_batch_behavior():
    _, _, model = _make_training_case()
    val_batches = torch.tensor([])
    was_training = model.training

    with pytest.raises(ValueError, match="Validation loader is empty."):
        evaluate(model, val_batches)

    assert model.training is was_training


def test_global_gradient_calculation():
    return 0