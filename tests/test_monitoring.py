# From root directory, run the following command to execute the test:
# python -m pytest tests/test_monitoring.py -v

from initial_transformer.model import *
from initial_transformer.config import ModelConfig, TrainingConfig
from initial_transformer.data import *
from initial_transformer.training import *
import torch
import math
import pytest
import initial_transformer.monitoring as monitoring_module
import initial_transformer.training as training_module
from types import SimpleNamespace
from test_training import ControlledModel_1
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


def test_timing_correctness(monkeypatch):
    
    # Check training block ends before validation starts
    # 1. Intercept the timing calls
    events = []

    original_clock = training_module.time.perf_counter

    def record_clock():
        timestamp = original_clock()
        events.append(("clock", timestamp))
        return timestamp
    
    # 2. Observe validation execution

    original_evaluate = training_module.evaluate

    def record_evaluate(*args, **kwargs):
        events.append(("validation_start", original_clock()))

        try:
            return original_evaluate(*args, **kwargs)
        finally:
            events.append(("validation_end", original_clock()))

    

    # Replace the clock reference used by training.py
    monkeypatch.setattr(
        training_module,
        "time",
        SimpleNamespace(perf_counter=record_clock)
    )
    # Replace the evaluate reference used by training.py
    monkeypatch.setattr(
        training_module,
        "evaluate",
        record_evaluate
)


    num_steps, eval_every, log_every = 3, 2, 2
    history, _ = _train_case_model(num_steps=num_steps, eval_every=eval_every, log_every=log_every)
    
    
    # Get clock readings only

    clock_times = [timestamp for kind, timestamp in events if kind == "clock"]
    starts = [t for kind, t in events if kind == "validation_start"]
    ends = [t for kind, t in events if kind == "validation_end"]    
    
    
    expected_steps = list(range(eval_every, num_steps, eval_every))
    expected_steps.append(num_steps)  # final step is always recorded

    assert len(clock_times) == 8
    assert len(starts) == len(ends) == len(expected_steps)
    assert history["train_block_end_steps"] == expected_steps
    assert history["val_steps"] == expected_steps
    assert len(history["train_block_seconds"]) == math.ceil(num_steps / eval_every)
    assert len(history["val_eval_seconds"]) == len(expected_steps)
    assert all(math.isfinite(d) and d > 0 for d in history["train_block_seconds"])
    assert all(math.isfinite(d) and d > 0 for d in history["val_eval_seconds"])
    
    
    # Training block ends before validation begins
    assert clock_times[1] <= starts[0]
    assert clock_times[5] <= starts[1]

    # Validation ends before the next training block starts
    assert ends[0] <= clock_times[4]    


    assert history["train_block_seconds"] == [
    clock_times[1] - clock_times[0],
    clock_times[5] - clock_times[4]
]

    assert history["val_eval_seconds"] == [
    clock_times[3] - clock_times[2],
    clock_times[7] - clock_times[6]
]
    
  
    for i, (start, end) in enumerate(zip(starts, ends)):
        timer_start = clock_times[2 + 4 * i]
        timer_end = clock_times[3 + 4 * i]
        assert timer_start <= start <= end <= timer_end


def test_logging_frequency(capsys):
    # checks that logging skips step 3 while training history still records all five steps. 
    num_steps, log_every = 5, 2
    history, _ = _train_case_model(
        num_steps=num_steps,
        eval_every=2,
        log_every=log_every,
    )
    output = capsys.readouterr().out
    logged_steps = [
        int(line.split()[1].split("/")[0])
        for line in output.splitlines()
        if line.startswith("Step ")
    ]

    assert logged_steps == [1, 2, 4, 5]
    assert len(history["train_loss"]) == num_steps
    assert len(history["train_tokens_seen"]) == num_steps


def test_device_synchronisation(monkeypatch):
    # 	Device synchronisation	test 
    # synchronize_device() is invoked at the required timing boundaries, 
    # so asynchronous accelerator work is completed before elapsed time is recorded
    
    events = []
    fake_clock = iter([10.0, 12.5, 20.0, 21.0, 23.0, 25.0, 28.0, 30])  # Distinct timestamps for start/end

    
    def fake_sync(device):
        events.append(("sync", str(device)))

    def fake_perf_counter():
            events.append(("timer",))
            return next(fake_clock)    

    monkeypatch.setattr(
        training_module,
        "time",
        SimpleNamespace(perf_counter=fake_perf_counter)
    )
    

    

    def fake_val_step(*args, **kwargs):
        events.append(("val_work",))
        return 1.0

    # Patch sync, timer, and phase functions
    monkeypatch.setattr(training_module, "synchronize_device", fake_sync)
    monkeypatch.setattr(training_module, "evaluate", fake_val_step) 


    num_steps, eval_every, log_every = 3, 2, 2
    history, _ = _train_case_model(num_steps=num_steps, eval_every=eval_every, log_every=log_every)

    # Extract event types
    event_types = [event[0] for event in events]

    # Define expected sequence

    expected_events = [
    "sync", "timer",
    "sync", "timer",
    "timer", "val_work", "sync", "timer",
    "timer",
    "sync", "timer",
    "timer", "val_work", "sync", "timer"
]
    assert event_types == expected_events


def test_cpu_memory_snapshot(monkeypatch):


    mib = 1024 ** 2

    # Simulate a process consuming exactly 64 MiB.
    class FakeProcess:
        def __init__(self, pid=None):
            self.pid = pid

        def memory_info(self):
            return SimpleNamespace(rss=64 * mib)

    monkeypatch.setattr(
        monitoring_module.psutil,
        "Process",
        FakeProcess
    )

    # Verify conversion from bytes to MiB.
    assert monitoring_module.cpu_memory_snapshot() == 64.0
    assert monitoring_module.cpu_memory_snapshot(FakeProcess()) == 64.0

    # Reject arguments that are not process instances.
    with pytest.raises(TypeError):
        monitoring_module.cpu_memory_snapshot(object())


def test_accelerator_memory_snapshot(monkeypatch):
    mib = 1024 ** 2

    cpu = torch.device("cpu")
    cuda = torch.device("cuda")
    mps = torch.device("mps")

    # CPU has no accelerator-memory statistics.
    assert monitoring_module.accelerator_memory_snapshot(cpu) == {}

    # Simulate CUDA memory statistics.
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated",
        lambda device: 64 * mib
    )
    monkeypatch.setattr(
        torch.cuda, "max_memory_reserved",
        lambda device: 96 * mib
    )

    assert monitoring_module.accelerator_memory_snapshot(cuda) == {
        "cuda_peak_allocated_mib": 64.0,
        "cuda_peak_reserved_mib": 96.0,
    }

    # Simulate MPS memory statistics.
    monkeypatch.setattr(
        torch.mps, "current_allocated_memory",
        lambda: 32 * mib
    )
    monkeypatch.setattr(
        torch.mps, "driver_allocated_memory",
        lambda: 48 * mib
    )

    assert monitoring_module.accelerator_memory_snapshot(mps) == {
        "mps_current_tensor_mib": 32.0,
        "mps_current_driver_mib": 48.0,
    }

    # Only CUDA should trigger peak-memory counter reset.
    reset_calls = []

    monkeypatch.setattr(
        torch.cuda,
        "reset_peak_memory_stats",
        lambda device: reset_calls.append(device)
    )

    monitoring_module.reset_accelerator_peak_memory(cuda)
    monitoring_module.reset_accelerator_peak_memory(cpu)

    assert reset_calls == [cuda]

    # Unsupported devices must be rejected by the snapshot function.
    with pytest.raises(ValueError):
        monitoring_module.accelerator_memory_snapshot(
            torch.device("meta")
        )


def test_estimated_flops_per_second():

    # Throughput = total estimated FLOPs / training duration.
    assert monitoring_module.estimated_flops_per_second(
        12_000, 3.0
    ) == 4_000.0

    # Zero computational workload is valid.
    assert monitoring_module.estimated_flops_per_second(
        0, 2.0
    ) == 0.0

    # A negative computational workload is invalid.
    with pytest.raises(ValueError):
        monitoring_module.estimated_flops_per_second(-100, 2.0)

    # Zero or negative training duration is invalid.
    with pytest.raises(ValueError):
        monitoring_module.estimated_flops_per_second(100, 0.0)

    with pytest.raises(ValueError):
        monitoring_module.estimated_flops_per_second(100, -2.0)

def test_parameter_breakdown():
    _,_, model = _make_training_case()
    expected_breakdown = {
        "token_embeddings": 480,
        "positional_encoding": 0,
        "self_attention": 2048,
        "feed_forward": 2144,
        "layer_norm": 160,
        "output_head": 480,
    }
    model_breakdown = monitoring_module.parameter_breakdown(model)
    assert model_breakdown == expected_breakdown

def test_transformer_flops_estimation():
    _, _, model = _make_training_case()

    # Model configuration: B=2, T=2, D=16, F=32, V=30, L=2
    batch_size, seq_len = 2, 2

    # Independent reference values derived from matrix multiplication costs
    # Self-attention: L * (8*B*T*D² + 4*B*T²*D)
    # Feed-forward:  4*L*B*T*D*F
    # Output head:   2*B*T*D*V
    # Training step: approximately 3 * forward FLOPs

    expected_flops = {
    "self_attention": 17408,
    "feed_forward": 16384,
    "output_head": 3840,
    "forward_total": 37632,
    "training_step_estimate": 112896,
}

    estimated_flops = monitoring_module.estimate_transformer_flops(
        model,
        batch_size=batch_size,
        seq_len=seq_len,
    )

    # Verify every component against its analytical reference
    assert estimated_flops == expected_flops


def test_make_parameter_groups():
    model_cfg = ModelConfig(
        vocab_size=2, d_model=2, n_heads=1, n_layers=2,
        d_ff=2, max_seq_len=12, dropout=0.0, positional="learned",
    )
    model = DecoderOnlyTransformer(model_cfg)
    breakdown = monitoring_module.make_parameter_groups(model)

    expected_groups = {
        "token_embeddings": [model.tokens],
        "positional_encoding": [model.positions],
        "self_attention": [block.self_attn for block in model.blocks],
        "feed_forward": [block.ffn for block in model.blocks],
        "layer_norm": [model.final_norm] + [
            norm for block in model.blocks for norm in (block.ln1, block.ln2)
        ],
        "output_head": [model.lm_head],
    }

    # Check classification against the parameters owned by each component.
    assert breakdown.keys() == expected_groups.keys()
    for group, modules in expected_groups.items():
        expected_ids = {id(param) for module in modules for param in module.parameters()}
        assert {id(param) for param in breakdown[group]} == expected_ids, group

    # Check that every model parameter appears exactly once.
    grouped_ids = [id(param) for params in breakdown.values() for param in params]
    assert set(grouped_ids) == {id(param) for param in model.parameters()}
    assert len(grouped_ids) == len(set(grouped_ids))


def test_model_agnostic_monitoring():
    torch.manual_seed(10)

    model = ControlledModel_1(vocab_size=5)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    train_batches = [
        (torch.tensor([[0, 1]]), torch.tensor([[1, 2]])),
    ]

    history = train_steps(
        model=model,
        train_loader=train_batches,
        optimizer=optimizer,
        num_steps=2,
        history=make_empty_training_history(),
        log_every=1,
        eval_every=1,
        parameter_groups=None,
        gradient_clipping=True,
    )

    assert history["train_tokens_seen"] == [2, 4]
    assert history["grad_steps"] == [1, 2]
    assert len(history["grad_norm"]) == 2
    assert len(history["grad_norm-post-clipping"]) == 2
    assert all(math.isfinite(norm) and norm > 0 for norm in history["grad_norm"])
    assert all(math.isfinite(norm) and norm > 0 for norm in history["grad_norm-post-clipping"])
    assert history["block-wise-gradients"] == []
    assert history["block-wise-gradients-post-clipping"] == []
    assert history["block-updates"] == []


def test_calculate_block_gradients():
    weight = torch.nn.Parameter(torch.zeros(2))
    bias = torch.nn.Parameter(torch.zeros(1))
    unused = torch.nn.Parameter(torch.zeros(1))
    weight.grad = torch.tensor([0.0, 3.0])
    bias.grad = torch.tensor([4.0])

    breakdown = monitoring_module.calculate_block_gradients({
        "active": [weight, bias, unused],
        "inactive": [unused],
    })

    assert breakdown.keys() == {"active"}
    assert breakdown["active"]["n_params"] == 3
    assert breakdown["active"]["total_gradient"] == pytest.approx(5.0)
    assert breakdown["active"]["scaled_gradient"] == pytest.approx(5.0 / math.sqrt(3))
