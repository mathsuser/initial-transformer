import copy
from initial_transformer.checkpointing import BestModelCheckpointingManager, ResumableCheckpointManager
from initial_transformer.config import TrainingConfig
from initial_transformer.training import train_steps
from training_helpers import make_empty_training_history
import pytest
import torch.nn as nn
import torch
import math
from pathlib import Path
from torchdata.stateful_dataloader import StatefulDataLoader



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
        loss = logits.square().mean()

        return logits, loss

def test_bestmodel_checkpoint_manager_creation(tmp_path):
    temp_dir = tmp_path
    model = ControlledModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    bestm_ckpt_manager = BestModelCheckpointingManager(
        model = model,
        optimizer=optimizer,
        checkpoint_dir= temp_dir
    )
    assert bestm_ckpt_manager.best_checkpoint_path is None
    assert bestm_ckpt_manager.best_val_loss == float("inf")
    assert bestm_ckpt_manager.checkpoint_dir == temp_dir
    assert bestm_ckpt_manager.model is model
    assert bestm_ckpt_manager.optimizer is optimizer

def test_resumable_checkpoint_manager_creation(tmp_path):
    temp_dir = tmp_path
    model = ControlledModel()
    sampling_generator = torch.Generator().manual_seed(4)
    data_loader = StatefulDataLoader(
        [
            (torch.tensor([[1, 2],
                           [3, 4]]),
             torch.tensor([[5, 6],
                           [7, 8]])),
        ],
        batch_size=None,
        generator=sampling_generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    bestm_ckpt_manager = BestModelCheckpointingManager(
        model = model,
        optimizer=optimizer,
        checkpoint_dir= temp_dir
    )
    resumable_ckpt_manager = ResumableCheckpointManager(
        model=model,
        optimizer=optimizer,
        data_loader=data_loader,
        sampling_generator=sampling_generator,
        history=make_empty_training_history(),
        lr_schedule=None,
        device="cpu",
        checkpoint_dir=temp_dir,
        keep_last_k=5,
        bestmodel_checkpoint_manager=bestm_ckpt_manager
    )
    assert resumable_ckpt_manager.model is model
    assert resumable_ckpt_manager.optimizer is optimizer
    assert resumable_ckpt_manager.checkpoint_dir == temp_dir
    assert resumable_ckpt_manager.keep_last_k == 5
    assert resumable_ckpt_manager.bestmodel_checkpoint_manager is bestm_ckpt_manager


def test_resumable_checkpoint_manager(tmp_path):
    temp_dir = tmp_path
    model = ControlledModel()
    sampling_generator = torch.Generator().manual_seed(4)
    data_loader = StatefulDataLoader(
        [
            (torch.tensor([[1, 2],
                           [3, 4]]),
             torch.tensor([[5, 6],
                           [7, 8]])),
        ],
        batch_size=None,
        generator=sampling_generator,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    bestm_ckpt_manager = BestModelCheckpointingManager(
        model = model,
        optimizer=optimizer,
        checkpoint_dir= temp_dir
    )
    resumable_ckpt_manager = ResumableCheckpointManager(
        model=model,
        optimizer=optimizer,
        data_loader=data_loader,
        sampling_generator=sampling_generator,
        history=make_empty_training_history(),
        lr_schedule=None,
        device="cpu",
        checkpoint_dir=temp_dir,
        keep_last_k=2,
        bestmodel_checkpoint_manager=bestm_ckpt_manager,
        save_every=3
    )


    # test saving frequency, file creation and retention of the latest keep_last_k checkpoints: 
    #     
    resumable_ckpt_manager.save_checkpoint(step = 5)
    resumable_ckpt_manager.save_checkpoint(step=3)
    checkpoint_nonsaved_path = tmp_path / "resumable_checkpoint_step_5.pt"
    assert not checkpoint_nonsaved_path.is_file()
    checkpoint_saved_path = tmp_path / "resumable_checkpoint_step_3.pt"
    assert checkpoint_saved_path.is_file() 
    resumable_ckpt_manager.save_checkpoint(step=6)
    checkpoint_saved_path_6 = tmp_path / "resumable_checkpoint_step_6.pt"
    assert checkpoint_saved_path_6.is_file()
    checkpoint_saved_path_9 = tmp_path / "resumable_checkpoint_step_9.pt"
    resumable_ckpt_manager.save_checkpoint(step=9)
    assert checkpoint_saved_path_9.is_file()
    available_checkpoints = list(temp_dir.glob('resumable_checkpoint_step_*.pt'))
    assert set(available_checkpoints) == set([Path(checkpoint_saved_path_6), Path(checkpoint_saved_path_9)])

def test_resumable_checkpoint_manager_restores_training_state(tmp_path):
    torch.manual_seed(42)
    model = ControlledModel()
    sampling_generator = torch.Generator().manual_seed(4)
    data_loader = StatefulDataLoader(
        [
            (torch.tensor([[1, 2]]), torch.tensor([[2, 3]])),
            (torch.tensor([[2, 3]]), torch.tensor([[3, 4]])),
            (torch.tensor([[3, 4]]), torch.tensor([[4, 0]])),
        ],
        batch_size=None,
        generator=sampling_generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    bestmodel_checkpoint_manager = BestModelCheckpointingManager(
        model=model,
        optimizer=optimizer,
        checkpoint_dir=tmp_path,
    )
    history = make_empty_training_history()
    lr_schedule = {1: 1e-3, 2: 5e-4}
    checkpoint_manager = ResumableCheckpointManager(
        model=model,
        optimizer=optimizer,
        data_loader=data_loader,
        sampling_generator=sampling_generator,
        history=history,
        lr_schedule=lr_schedule,
        device="cpu",
        checkpoint_dir=tmp_path,
        keep_last_k=2,
        bestmodel_checkpoint_manager=bestmodel_checkpoint_manager,
        save_every=1,
    )

    data_loader_iterator = iter(data_loader)
    input_ids, targets = next(data_loader_iterator)
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(input_ids, targets)
    loss.backward()
    optimizer.step()

    torch.rand(3, generator=sampling_generator)
    torch.rand(3)
    history["train_loss"] = [loss.item()]
    history["train_tokens_seen"] = [targets.numel()]
    history["val_loss"] = [0.25]
    history["val_perplexity"] = [math.exp(0.25)]
    history["val_steps"] = [1]
    history["val_tokens_seen"] = [targets.numel()]
    bestmodel_checkpoint_manager.save_checkpoint(step=1, val_loss=0.25)

    model_snapshot = copy.deepcopy(model.state_dict())
    optimizer_snapshot = copy.deepcopy(optimizer.state_dict())
    data_loader_snapshot = copy.deepcopy(data_loader.state_dict())
    history_snapshot = copy.deepcopy(history)
    lr_schedule_snapshot = copy.deepcopy(lr_schedule)
    sampling_rng_snapshot = sampling_generator.get_state().clone()
    cpu_rng_snapshot = torch.get_rng_state().clone()
    best_val_loss_snapshot = bestmodel_checkpoint_manager.best_val_loss
    best_checkpoint_path_snapshot = bestmodel_checkpoint_manager.best_checkpoint_path

    checkpoint_manager.save_checkpoint(step=1)
    checkpoint_path = tmp_path / "resumable_checkpoint_step_1.pt"

    next_input_ids, next_targets = next(data_loader_iterator)
    optimizer.zero_grad(set_to_none=True)
    _, next_loss = model(next_input_ids, next_targets)
    next_loss.backward()
    optimizer.step()
    torch.rand(3, generator=sampling_generator)
    torch.rand(3)
    history["train_loss"].append(-1.0)
    history["train_tokens_seen"][0] = -1
    history["val_loss"][0] = -1.0
    lr_schedule.clear()
    lr_schedule.update({99: 99.0})
    bestmodel_checkpoint_manager.save_checkpoint(step=2, val_loss=0.1)

    next_step = checkpoint_manager.load_checkpoint(checkpoint_path)

    assert next_step == 2
    for name, expected_tensor in model_snapshot.items():
        torch.testing.assert_close(
            model.state_dict()[name],
            expected_tensor,
            rtol=0,
            atol=0,
        )

    restored_optimizer_state = optimizer.state_dict()
    assert restored_optimizer_state["param_groups"] == optimizer_snapshot["param_groups"]
    assert restored_optimizer_state["state"].keys() == optimizer_snapshot["state"].keys()
    for parameter_id, expected_state in optimizer_snapshot["state"].items():
        restored_state = restored_optimizer_state["state"][parameter_id]
        assert restored_state.keys() == expected_state.keys()
        for state_name, expected_value in expected_state.items():
            restored_value = restored_state[state_name]
            if isinstance(expected_value, torch.Tensor):
                torch.testing.assert_close(restored_value, expected_value, rtol=0, atol=0)
            else:
                assert restored_value == expected_value

    assert history == history_snapshot
    assert lr_schedule == lr_schedule_snapshot
    assert torch.equal(sampling_generator.get_state(), sampling_rng_snapshot)
    assert torch.equal(torch.get_rng_state(), cpu_rng_snapshot)
    assert data_loader.state_dict() == data_loader_snapshot # Do not assume that immediate dictionary equality establishes correct restoration of the sampling position.
    assert bestmodel_checkpoint_manager.best_val_loss == best_val_loss_snapshot
    assert bestmodel_checkpoint_manager.best_checkpoint_path == best_checkpoint_path_snapshot




@pytest.mark.parametrize(
    (
        "inconsistent_history_field",
        "restore_device",
        "restore_schedule",
        "error_message",
    ),
    [
        pytest.param(
            "train_loss",
            "cpu",
            {1: 1.0},
            r"^Inconsistent checkpoint state\.$",
            id="inconsistent-train-loss",
        ),
        pytest.param(
            "train_tokens_seen",
            "cpu",
            {1: 1.0},
            r"^Inconsistent checkpoint state\.$",
            id="inconsistent-train-tokens-seen",
        ),
        pytest.param(
            None,
            "mps",
            {1: 1.0},
            r"^Device configuration mismatch\.$",
            id="device-mismatch",
        ),
        pytest.param(
            None,
            "cpu",
            None,
            r"^LR schedule configuration mismatch\.$",
            id="lr-schedule-mismatch",
        ),
    ],
)
def test_resumable_checkpoint_manager_rejects_incompatible_state(
    tmp_path,
    inconsistent_history_field,
    restore_device,
    restore_schedule,
    error_message,
):
    model = ControlledModel()
    sampling_generator = torch.Generator().manual_seed(4)
    data_loader = StatefulDataLoader(
        [
            (
                torch.tensor([[1, 2], [3, 4]]),
                torch.tensor([[5, 6], [7, 8]]),
            ),
        ],
        batch_size=None,
        generator=sampling_generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    bestmodel_checkpoint_manager = BestModelCheckpointingManager(
        model=model,
        optimizer=optimizer,
        checkpoint_dir=tmp_path,
    )
    history = make_empty_training_history()
    history["train_loss"] = [1.0]
    history["train_tokens_seen"] = [10]
    if inconsistent_history_field is not None:
        history[inconsistent_history_field] = []

    checkpoint_manager = ResumableCheckpointManager(
        model=model,
        optimizer=optimizer,
        data_loader=data_loader,
        sampling_generator=sampling_generator,
        history=history,
        lr_schedule={1: 1.0},
        device="cpu",
        checkpoint_dir=tmp_path,
        keep_last_k=1,
        bestmodel_checkpoint_manager=bestmodel_checkpoint_manager,
        save_every=1,
    )
    checkpoint_manager.save_checkpoint(step=1)

    checkpoint_manager.device = restore_device
    checkpoint_manager.lr_schedule = restore_schedule
    with pytest.raises(ValueError, match=error_message):
        checkpoint_manager.load_checkpoint(
            tmp_path / "resumable_checkpoint_step_1.pt"
        )


def test_resumable_checkpoint_manager_preserves_checkpoint_when_save_fails(
    tmp_path,
    monkeypatch,
):
    model = ControlledModel()
    sampling_generator = torch.Generator().manual_seed(4)
    data_loader = StatefulDataLoader(
        [
            (
                torch.tensor([[1, 2], [3, 4]]),
                torch.tensor([[5, 6], [7, 8]]),
            ),
        ],
        batch_size=None,
        generator=sampling_generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    bestmodel_checkpoint_manager = BestModelCheckpointingManager(
        model=model,
        optimizer=optimizer,
        checkpoint_dir=tmp_path,
    )
    checkpoint_manager = ResumableCheckpointManager(
        model=model,
        optimizer=optimizer,
        data_loader=data_loader,
        sampling_generator=sampling_generator,
        history=make_empty_training_history(),
        lr_schedule=None,
        device="cpu",
        checkpoint_dir=tmp_path,
        keep_last_k=1,
        bestmodel_checkpoint_manager=bestmodel_checkpoint_manager,
        save_every=1,
    )
    checkpoint_manager.save_checkpoint(step=1)
    checkpoint_path = tmp_path / "resumable_checkpoint_step_1.pt"
    original_checkpoint_content = checkpoint_path.read_bytes()

    def fail_after_partial_write(_, checkpoint_temp_path):
        Path(checkpoint_temp_path).write_bytes(b"partial checkpoint")
        raise OSError("Simulated checkpoint write failure")

    monkeypatch.setattr(torch, "save", fail_after_partial_write)
    with pytest.raises(RuntimeError, match="Failed to save checkpoint") as exc_info:
        checkpoint_manager.save_checkpoint(step=1)

    assert isinstance(exc_info.value.__cause__, OSError)
    assert checkpoint_path.read_bytes() == original_checkpoint_content
    saved_checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    assert saved_checkpoint["step"] == 1




def test_bestmodel_checkpoint_manager(tmp_path):
    temp_dir = tmp_path
    model = ControlledModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    _, loss = model(torch.tensor([[1, 2]]))
    loss.backward()
    optimizer.step()

    bestm_ckpt_manager = BestModelCheckpointingManager(
        model = model,
        optimizer=optimizer,
        checkpoint_dir= temp_dir
    )

    val_loss = 10
    bestm_ckpt_manager.save_checkpoint(step = 9, val_loss=val_loss)
    checkpoint_path = tmp_path / "checkpoint_step_9.pt"
    assert checkpoint_path.is_file()
    assert Path(bestm_ckpt_manager.best_checkpoint_path) == checkpoint_path
    assert bestm_ckpt_manager.best_val_loss == 10

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    assert checkpoint['step'] == 9
    assert checkpoint['val_loss'] == val_loss
    for name, expected_tensor in model.state_dict().items():
        torch.testing.assert_close(checkpoint['model_state_dict'][name], expected_tensor, rtol = 0, atol = 0)

    saved_optimizer_state = checkpoint['optimizer_state_dict']
    expected_optimizer_state = optimizer.state_dict()
    assert saved_optimizer_state['param_groups'] == expected_optimizer_state['param_groups']
    assert saved_optimizer_state['state'].keys() == expected_optimizer_state['state'].keys()
    for parameter_id, expected_state in expected_optimizer_state['state'].items():
        saved_state = saved_optimizer_state['state'][parameter_id]
        assert saved_state.keys() == expected_state.keys()
        for state_name, expected_value in expected_state.items():
            saved_value = saved_state[state_name]
            if isinstance(expected_value, torch.Tensor):
                torch.testing.assert_close(saved_value, expected_value)
            else:
                assert saved_value == expected_value
    bestm_ckpt_manager.save_checkpoint(step=10, val_loss=8)
    improved_checkpoint_path = tmp_path / "checkpoint_step_10.pt"
    assert improved_checkpoint_path.is_file()
    assert Path(bestm_ckpt_manager.best_checkpoint_path) == improved_checkpoint_path
    assert bestm_ckpt_manager.best_val_loss == 8

    for step, val_loss in ((11, 8), (12, 9)):
        bestm_ckpt_manager.save_checkpoint(step=step, val_loss=val_loss)
        assert not (tmp_path / f"checkpoint_step_{step}.pt").exists()
        assert Path(bestm_ckpt_manager.best_checkpoint_path) == improved_checkpoint_path
        assert bestm_ckpt_manager.best_val_loss == 8

    improved_checkpoint = torch.load(
        improved_checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    assert improved_checkpoint["step"] == 10
    assert improved_checkpoint["val_loss"] == 8

