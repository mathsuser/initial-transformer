# From root directory, run the following command to execute the test:
# python -m pytest tests/test_monitoring.py -v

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




def test_timing_correctness(monkeypatch):
    
    # Check training block ends before validation starts
    # 1. Intercept the timing calls
    import initial_transformer.training as training_module

    events = []

    original_clock = training_module.time.perf_counter

    def record_clock():
        timestamp = original_clock()
        events.append(("clock", timestamp))
        return timestamp

    monkeypatch.setattr(
        training_module.time,
        "perf_counter",
        record_clock
    )
    # 2. Observe validation execution

    original_evaluate = training_module.evaluate

    def record_evaluate(*args, **kwargs):
        events.append(("validation_start", original_clock()))

        try:
            return original_evaluate(*args, **kwargs)
        finally:
            events.append(("validation_end", original_clock()))

    from types import SimpleNamespace

    monkeypatch.setattr(
        training_module,
        "time",
        SimpleNamespace(perf_counter=record_clock)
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



    