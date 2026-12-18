# From root directory, run the following command to execute the test:
# python -m pytest tests/test_training.py -v

from initial_transformer.model import *
from initial_transformer.config import ModelConfig, TrainingConfig, SchedulerConfig, Scheduler
from initial_transformer.data import *
from initial_transformer.training import *
import torch
import math
import pytest
import copy
from training_helpers import make_empty_training_history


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
        history=make_empty_training_history(),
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
        history=make_empty_training_history(),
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

def test_gradient_accumulation_unequal_micro_batch_sizes():
    torch.manual_seed(23)
    model = ControlledModel_1(vocab_size=60)
    model_ref = copy.deepcopy(model)
    model_train = copy.deepcopy(model)
    train_cfg = TrainingConfig(num_steps=1, eval_every=1,log_every=1)
    optimizer_ref = torch.optim.SGD(model_ref.parameters(), lr=1)
    optimizer_train = torch.optim.SGD(model_train.parameters(), lr=1)  
    # Batch 1: 2 sequences, 4 target tokens

    x_1 = torch.tensor([[10, 11],
                  [20, 21]])  # inputs

    y_1 = torch.tensor([[11, 12],
                  [21, 22]])  # next-token targets
    # Batch 2: 1 sequence, 2 target tokens. 
    x_2 = torch.tensor([[30, 31]])  # inputs, shape (1, 2)
    y_2 = torch.tensor([[31, 32]])  # targets, shape (1, 2)

    train_batches = [(x_1, y_1), (x_2, y_2)]
    
    # calculate independently the updated gradient for each batch
    model_ref.zero_grad(set_to_none=True)
    _, loss_1 = model_ref(x_1)  # ControlledModel_1's toy loss uses x
    ref_loss_1 = loss_1.detach().item()
    loss_1.backward()
    grad_ref_1 = {
                name: param.grad.detach().clone()
                for name, param in model_ref.named_parameters()
            } 
    model_ref.zero_grad(set_to_none=True)
    _, loss_2 = model_ref(x_2)  # ControlledModel_1's toy loss uses x
    ref_loss_2 = loss_2.detach().item()
    loss_2.backward()
    grad_ref_2 = {
                    name: param.grad.detach().clone()
                    for name, param in model_ref.named_parameters()
                }
    assert grad_ref_1.keys() == grad_ref_2.keys()
    grad_expected =  {
                    name: (4/6) * grad_ref_1[name] + (2/6)* grad_ref_2[name]
                    for name in grad_ref_1
                } 
    
    # train the model using train_steps: 
    history = train_steps(
                    model=model_train,
                    train_loader=train_batches,
                    optimizer=optimizer_train,
                    num_steps=train_cfg.num_steps,
                    history=make_empty_training_history(),
                    log_every=train_cfg.log_every,
                    eval_every=None,
                    gradient_accumulation_steps= 2
                )    
    grad_model = {
                    name: param.grad.detach().clone()
                    for name, param in model_train.named_parameters()
                }
    
    assert grad_model.keys() == grad_expected.keys()

    for name in grad_expected:
            torch.testing.assert_close(
                grad_expected[name],
                grad_model[name],
                rtol=1e-6,
                atol=1e-6,
            )

    assert history["train_tokens_seen"] == [6]

    expected_loss = (4/6) * ref_loss_1 + (2/6) * ref_loss_2

    assert history["train_loss"] == pytest.approx(
        [expected_loss], rel=1e-6, abs=1e-6
        )
        

def test_gradient_accumulation_successive_accumulation_windows():
    torch.manual_seed(23)
    train_batches = [
        (torch.tensor([[10, 11],
                  [20, 21]]),
        
        torch.tensor([[11, 12],
                  [21, 22]])),

        (torch.tensor([[12, 13],
                          [22, 23]]),
                
        torch.tensor([[13, 14],
                          [23, 24]])),

        (torch.tensor([[14, 15], [24, 25]]),
        torch.tensor([[15, 16], [25, 26]])),

        (torch.tensor([[16, 17], [26, 27]]),
        torch.tensor([[17, 18], [27, 28]])),
    ]
    x_ref_1 = torch.cat([x for x, _ in train_batches[:2]], dim=0)
    x_ref_2 = torch.cat([x for x, _ in train_batches[2:]], dim=0)
    model = ControlledModel_1(vocab_size=30)
    model_ref = copy.deepcopy(model)
    model_train = copy.deepcopy(model)
    train_cfg = TrainingConfig(num_steps=2,log_every=1)
    optimizer_ref = torch.optim.SGD(model_ref.parameters(), lr=1)
    optimizer_train = torch.optim.SGD(model_train.parameters(), lr=1)

    # train the model using train_steps: 
    history = train_steps(
                        model=model_train,
                        train_loader=train_batches,
                        optimizer=optimizer_train,
                        num_steps=train_cfg.num_steps,
                        history=make_empty_training_history(),
                        log_every=train_cfg.log_every,
                        eval_every=None,
                        gradient_accumulation_steps= 2
                    )
    
    ref_loss = []
    model_ref.zero_grad(set_to_none=True)
    _, loss = model_ref(x_ref_1)  # ControlledModel_1's toy loss uses x_ref one large batch
    ref_loss.append(loss.detach().item())
    loss.backward()
    optimizer_ref.step()
    model_ref.zero_grad(set_to_none=True)
    _, loss = model_ref(x_ref_2)  # ControlledModel_1's toy loss uses x_ref one large batch
    ref_loss.append(loss.detach().item())
    loss.backward()
    grad_ref = {
        name: param.grad.detach().clone()
        for name, param in model_ref.named_parameters()
    }
    optimizer_ref.step()

    assert history["train_loss"] == pytest.approx(ref_loss, rel=1e-6, abs=1e-6) #compare both losses

    theta_ref = {
        name: param.detach().clone()
        for name, param in model_ref.named_parameters()
    }
    theta_train = {
        name: param.detach().clone()
        for name, param in model_train.named_parameters()
    }
    grad_train = {
        name: param.grad.detach().clone()
        for name, param in model_train.named_parameters()
    }

    assert theta_ref.keys() == theta_train.keys()
    for name in theta_ref:
        torch.testing.assert_close(
            theta_ref[name],
            theta_train[name],
            rtol=1e-6,
            atol=1e-6,
        )

    assert grad_ref.keys() == grad_train.keys()
    for name in grad_ref:
        torch.testing.assert_close(
            grad_ref[name],
            grad_train[name],
            rtol=1e-6,
            atol=1e-6,
        )
    
def test_gradient_accumulation_epoch_handling():
    torch.manual_seed(23)
    model = ControlledModel_1(vocab_size=30)
    train_cfg = TrainingConfig(num_steps=2,log_every=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=1)
    train_batches = [
            (torch.tensor([[1, 2],
                      [3, 4]]),
            
            torch.tensor([[5, 6],
                      [7, 8]])),]

    history = train_steps(
                        model=model,
                        train_loader=train_batches,
                        optimizer=optimizer,
                        num_steps=train_cfg.num_steps,
                        history=make_empty_training_history(),
                        log_every=train_cfg.log_every,
                        eval_every=None,
                        gradient_accumulation_steps= 4
                    )
    assert history["train_tokens_seen"] == [4, 8]
        
def test_gradient_accumulation_iterator_restart():
    torch.manual_seed(23)

    train_batches = [
        (torch.tensor([[0, 1], [10, 11]]),
         torch.tensor([[1, 2], [11, 12]])),
        (torch.tensor([[2, 3], [12, 13]]),
         torch.tensor([[3, 4], [13, 14]])),
        (torch.tensor([[4, 5], [14, 15]]),
         torch.tensor([[5, 6], [15, 16]])),
        (torch.tensor([[6, 7], [16, 17]]),
         torch.tensor([[7, 8], [17, 18]])),
        (torch.tensor([[8, 9], [18, 19]]),
         torch.tensor([[9, 10], [19, 20]])),
    ]

    model = ControlledModel_1(vocab_size=30)
    model_ref = copy.deepcopy(model)
    model_train = copy.deepcopy(model)

    optimizer_ref = torch.optim.SGD(model_ref.parameters(), lr=0.05)
    optimizer_train = torch.optim.SGD(model_train.parameters(), lr=0.05)

    # Reference windows: batches 1–2, 3–4, 5, then 1–2 after restart.
    ref_windows = [
        train_batches[0:2],
        train_batches[2:4],
        train_batches[4:5],
        train_batches[0:2],
    ]

    ref_losses = []
    for window in ref_windows:
        x_ref = torch.cat([x for x, _ in window], dim=0)

        model_ref.zero_grad(set_to_none=True)
        _, loss = model_ref(x_ref)
        ref_losses.append(loss.detach().item())
        loss.backward()
        optimizer_ref.step()

    history = train_steps(
        model=model_train,
        train_loader=train_batches,
        optimizer=optimizer_train,
        num_steps=4,
        history=make_empty_training_history(),
        log_every=1,
        eval_every=None,
        gradient_accumulation_steps=2,
    )

    assert history["train_tokens_seen"] == [8, 16, 20, 28]
    assert history["train_loss"] == pytest.approx(
        ref_losses, rel=1e-6, abs=1e-6
    )

    theta_ref = {
        name: param.detach().clone()
        for name, param in model_ref.named_parameters()
    }
    theta_train = {
        name: param.detach().clone()
        for name, param in model_train.named_parameters()
    }
    grad_ref = {
        name: param.grad.detach().clone()
        for name, param in model_ref.named_parameters()
    }
    grad_train = {
        name: param.grad.detach().clone()
        for name, param in model_train.named_parameters()
    }

    assert theta_ref.keys() == theta_train.keys()
    for name in theta_ref:
        torch.testing.assert_close(theta_ref[name], theta_train[name])

    assert grad_ref.keys() == grad_train.keys()
    for name in grad_ref:
        torch.testing.assert_close(grad_ref[name], grad_train[name])




def test_gradient_accumulation_failures():
    torch.manual_seed(23)
    model = ControlledModel_1(vocab_size=12)
    model_inf_loss = ControlledModel(vocab_size=20)
    input_ids = [
        (torch.tensor([[1, 2],
                  [3, 4]]),
        
        torch.tensor([[5, 6],
                  [7, 8]])),]
    train_loader = iter(input_ids)
    empty_train_batches = torch.tensor([])
    train_cfg = TrainingConfig(num_steps=2,log_every=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=1)
    optimizer_inf_loss = torch.optim.SGD(model_inf_loss.parameters(), lr=1)

    with pytest.raises(ValueError, match="train_loader could not supply a batch at step 1. Provide enough batches for num_steps or a loader that can restart."):
        # train the model using train_steps: 
        history = train_steps(
                        model=model,
                        train_loader=empty_train_batches,
                        optimizer=optimizer,
                        num_steps=train_cfg.num_steps,
                        history=make_empty_training_history(),
                        log_every=train_cfg.log_every,
                        eval_every=None,
                        gradient_accumulation_steps= 2
                    )        
    with pytest.raises(ValueError, match="Loss is NaN or Inf at step 1."):
        _ = train_steps(
                        model=model_inf_loss,
                        train_loader=input_ids,
                        optimizer=optimizer_inf_loss,
                        num_steps=train_cfg.num_steps,
                        history=make_empty_training_history(),
                        log_every=train_cfg.log_every,
                        eval_every=None,
                        gradient_accumulation_steps= 2
                    ) 
    with pytest.raises(ValueError, match="train_loader could not supply a batch at step 2. Provide enough batches for num_steps or a loader that can restart."):
            # train the model using train_steps: 
            history = train_steps(
                            model=model,
                            train_loader=train_loader,
                            optimizer=optimizer,
                            num_steps=train_cfg.num_steps,
                            history=make_empty_training_history(),
                            log_every=train_cfg.log_every,
                            eval_every=None,
                            gradient_accumulation_steps= 2
                        )        


def test_gradient_accumulation_behavior(): 
    torch.manual_seed(23)
    model = ControlledModel_1(vocab_size=12)
    model_ref = copy.deepcopy(model)
    model_train = copy.deepcopy(model)
    # (x, y) pairs; x and y must have the same shape
    train_micro_batches = [
            (torch.tensor([[0, 1], [2, 3]]), torch.tensor([[1, 2], [3, 4]])),
            
            
            (torch.tensor([[4, 5], [6, 7]]), torch.tensor([[5, 6], [7, 8]])),
        ]
    x_ref = torch.cat([x for x, _ in train_micro_batches], dim=0)

    train_cfg = TrainingConfig(num_steps=1, eval_every=1,log_every=1)
    optimizer_ref = torch.optim.SGD(model_ref.parameters(), lr=1)
    optimizer_train = torch.optim.SGD(model_train.parameters(), lr=1)
    # train the model using train_steps: 
    history = train_steps(
                    model=model_train,
                    train_loader=train_micro_batches,
                    optimizer=optimizer_train,
                    num_steps=train_cfg.num_steps,
                    history=make_empty_training_history(),
                    log_every=train_cfg.log_every,
                    eval_every=None,
                    gradient_accumulation_steps= 2
                )
    
    # calculate independently the updated gradient and parameters
    model_ref.zero_grad(set_to_none=True)
    _, loss = model_ref(x_ref)  # ControlledModel_1's toy loss uses x
    ref_loss = loss.detach().item()
    loss.backward()
    optimizer_ref.step()

    # get the grads and thetas

    assert math.isclose(ref_loss, history["train_loss"][-1], rel_tol=1e-6, abs_tol=1e-6)

    theta_ref = {name: param.detach().clone()
                     for name, param in model_ref.named_parameters()}
    theta_train = {name: param.detach().clone()
                         for name, param in model_train.named_parameters()}

    
    grad_ref = {
            name: param.grad.detach().clone()
            for name, param in model_ref.named_parameters()
        }
    
    grad_train = {
                name: param.grad.detach().clone()
                for name, param in model_train.named_parameters()
            }
    assert grad_ref.keys() == grad_train.keys()

    for name in grad_ref:
        torch.testing.assert_close(
            grad_ref[name],
            grad_train[name],
            rtol=1e-6,
            atol=1e-6,
        )

    for name in theta_ref:
            torch.testing.assert_close(
                theta_ref[name],
                theta_train[name],
                rtol=1e-6,
                atol=1e-6,
            )   
    assert len(history["train_loss"]) == 1             

def test_gradient_accumulation_default_behavior():
    torch.manual_seed(23)
    model = ControlledModel_1(vocab_size=12)
    import copy
    model_ref = copy.deepcopy(model)
    model_train = copy.deepcopy(model)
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
                    history=make_empty_training_history(),
                    log_every=train_cfg.log_every,
                    eval_every=None,
                )
    
    
    # calculate expected values independently using model_reference

    ref_loss = []

    for x, _ in train_batches[:2]:
        model_ref.zero_grad(set_to_none=True)
        _, loss = model_ref(x)  # ControlledModel_1's toy loss uses x
        ref_loss.append(loss.detach().item())
        loss.backward()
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
            history=make_empty_training_history(),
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
            history=make_empty_training_history(),
            eval_every=None,
        )


def test_evaluate_no_batch_behavior():
    _, _, model = _make_training_case()
    val_batches = torch.tensor([])
    was_training = model.training

    with pytest.raises(ValueError, match="Validation loader is empty."):
        evaluate(model, val_batches)

    assert model.training is was_training



def test_gradient_clipping_limits_optimizer_update():
    model = ControlledModel_1(vocab_size=5)
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(0.5)

    initial_params = [param.detach().clone() for param in model.parameters()]
    learning_rate = 0.1
    max_norm = 0.1
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    train_batches = [
        (torch.tensor([[0, 1]]), torch.tensor([[1, 2]])),
    ]

    history = train_steps(
        model=model,
        train_loader=train_batches,
        optimizer=optimizer,
        num_steps=1,
        history=make_empty_training_history(),
        eval_every=1,
        gradient_clipping=True,
        max_norm=max_norm,
    )

    assert history["grad_norm"][0] > max_norm
    assert history["grad_norm-post-clipping"] == pytest.approx([max_norm], rel=1e-5)

    # Plain SGD applies the clipped gradient scaled by the learning rate.
    updates = torch.cat([
        (param.detach() - initial_param).flatten()
        for param, initial_param in zip(model.parameters(), initial_params)
    ])
    assert updates.norm().item() == pytest.approx(learning_rate * max_norm, rel=1e-5)


def test_training_with_scheduler():
    torch.manual_seed(23)
    train_batches = [
        (torch.tensor([[0, 1]]), torch.tensor([[1, 2]])),
        (torch.tensor([[1, 2]]), torch.tensor([[2, 3]])),
        (torch.tensor([[2, 3]]), torch.tensor([[3, 4]])),
    ]
    num_steps = len(train_batches)
    model_ref = ControlledModel_1()
    model_train = copy.deepcopy(model_ref)
    scheduler_cfg = SchedulerConfig(
        schedule="exponential",
        schedule_kwargs={"gamma": 0.5},
        warm_up=True,
        warm_up_duration=2,
        initial_lr=1,
        peak_lr=2,
    )
    scheduler = Scheduler(config=scheduler_cfg, num_steps=num_steps, optimizer_lr=1)
    optimizer_ref = torch.optim.SGD(model_ref.parameters(), lr=1)
    optimizer_train = torch.optim.SGD(model_train.parameters(), lr=1)

    expected_schedule = {1: 1.0, 2: 1.5, 3: 2.0}
    ref_losses = []
    for step, (x_ref, _) in enumerate(train_batches, start=1):
        optimizer_ref.param_groups[0]["lr"] = expected_schedule[step]
        model_ref.zero_grad(set_to_none=True)
        _, loss = model_ref(x_ref)
        ref_losses.append(loss.detach().item())
        loss.backward()
        optimizer_ref.step()

    history = train_steps(
        model=model_train,
        train_loader=train_batches,
        optimizer=optimizer_train,
        num_steps=num_steps,
        history=make_empty_training_history(),
        lr_schedule=scheduler.get_schedule(),
        gradient_accumulation_steps=1,
    )

    assert history["lr_scheduler"] == list(expected_schedule.values())
    assert history["train_loss"] == pytest.approx(ref_losses)
    for param_train, param_ref in zip(model_train.parameters(), model_ref.parameters()):
        torch.testing.assert_close(param_train, param_ref)
