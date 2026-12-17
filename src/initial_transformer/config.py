
# config.py
"""
This module defines configuration classes for the model, data, training, and runtime settings.
PS: the pad_id parameter in ModelConfig is not used in the current implementation, but it is included for potential future use. 
"""


from dataclasses import dataclass
import torch
import math
from pathlib import Path

ALLOWED_OPTIMIZERS = {"SGD", "Adam", "AdamW"} # List of supported optimizers for this project

@dataclass # the @dataclass decorator is used to automatically generate special methods like __init__() and __repr__() for the class, making it easier to create and manage configuration objects.
class ModelConfig: # this class defines the configuration parameters for the model
    vocab_size: int
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 512
    max_seq_len: int = 32
    dropout: float = 0.1
    positional: str = "sinusoidal"
    activation: str = "gelu"
    scale_embeddings: bool = False
    pad_id: int | None = None # this parameter is used to specify the padding token ID for the model. If set to None, no padding token is used. It is important for handling variable-length sequences in the input data.

    def __post_init__(self):
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

        if self.d_model <= 0:
            raise ValueError("d_model must be positive")

        if self.n_heads <= 0:
            raise ValueError("n_heads must be positive")

        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        if self.n_layers <= 0:
            raise ValueError("n_layers must be positive")

        if self.d_ff <= 0:
            raise ValueError("d_ff must be positive")

        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")

        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")

        if self.positional not in {"sinusoidal", "learned"}:
            raise ValueError("positional must be 'sinusoidal' or 'learned'")

        if self.activation not in {"relu", "gelu"}:
            raise ValueError("activation must be 'relu' or 'gelu'")


@dataclass
class DataConfig: # this class defines the configuration parameters for the data processing
    train_fraction: float = 0.9
    context_length: int = 32
    train_stride: int = 8
    val_stride: int = 32
    micro_batch_size: int = 8

    def __post_init__(self):
        if not (0.0 < self.train_fraction < 1.0):
            raise ValueError("train_fraction must be in (0, 1)")

        if self.context_length <= 0:
            raise ValueError("context_length must be positive")

        if self.train_stride <= 0:
            raise ValueError("train_stride must be positive")

        if self.val_stride <= 0:
            raise ValueError("val_stride must be positive")

        if self.micro_batch_size <= 0:
            raise ValueError("batch_size must be positive")


@dataclass
class TrainingConfig: # this class defines the configuration parameters for the training process
    optimizer_name: str = "Adam"
    optimizer_kwargs: dict | None = None
    num_steps: int = 200
    seed: int = 42
    eval_every: int = 50
    log_every: int = 10
    train_eval_seed: int = 42
    train_eval_subset_size: int = 256
    sampling_seed: int = 47
    gradient_clipping: bool = False
    max_norm: float  = 1.0
    gradient_accumulation_steps: int = 1
    save_every: int = 10
    keep_last_k: int = 3
    start_step: int = 1
    def __post_init__(self):

        if self.optimizer_name not in ALLOWED_OPTIMIZERS:
            raise ValueError(f"Unsupported optimizer: {self.optimizer_name}. Choose from {ALLOWED_OPTIMIZERS}")
        if self.num_steps <= 0:
            raise ValueError("num_steps must be positive")
        if type(self.start_step) is not int:
            raise TypeError("start_step must be an integer.")
        if self.start_step < 1 or self.start_step > self.num_steps:
            raise ValueError(f"start_step must be in [1, {self.num_steps}].")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.train_eval_seed < 0:
            raise ValueError("train_eval_seed must be non-negative")
        if self.sampling_seed < 0:
            raise ValueError("sampling_seed must be non-negative")
        if self.train_eval_subset_size <= 0:
            raise ValueError("train_eval_subset_size must be positive")
        if self.eval_every <= 0:
            raise ValueError("eval_every must be positive")
        if self.log_every <= 0:
             raise ValueError("log_every must be positive")
        if self.max_norm <= 0 or not math.isfinite(self.max_norm):
            raise ValueError("max_norm must be positive and finite. ")
        if not isinstance(self.gradient_accumulation_steps, int):
            raise TypeError("gradient_accumulation_steps must be an integer.")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1.")
        if type(self.save_every) is not int:
            raise TypeError("save_every must be an integer.")
        if self.save_every <= 0:
            raise ValueError("save_every must be positive.")
        if type(self.keep_last_k) is not int:
            raise TypeError("keep_last_k must be an integer.")
        if self.keep_last_k <= 0:
            raise ValueError("keep_last_k must be positive.")
        
@dataclass
class SchedulerConfig:
    schedule: str = "constant"
    schedule_kwargs: dict | None = None
    warm_up: bool = False
    warm_up_duration: int | None = None
    initial_lr: float | None = None
    peak_lr: float | None = None
    def __post_init__(self):
        if self.schedule not in AVAILABLE_DECAY_POLICIES:
            raise ValueError(f"Unsupported schedule: {self.schedule}. Choose from {', '.join(AVAILABLE_DECAY_POLICIES)}")
        if not isinstance(self.warm_up, bool):
            raise TypeError("warm_up must be Boolean.")            
        if self.warm_up and type(self.warm_up_duration) is not int:
            raise TypeError("warm_up_duration must be an integer.")
        if self.warm_up and type(self.initial_lr) not in (int, float):
            raise TypeError("initial_lr must be a number.")
        if self.warm_up and self.warm_up_duration <= 0:
            raise ValueError("warm_up_duration must be strictly positive")
        if self.warm_up  and  (self.initial_lr < 0 or not math.isfinite(self.initial_lr)):
            raise ValueError("initial_lr must be non-negative and finite. ")
            
            


def _validate_schedule_kwargs(schedule: str, peak_lr: float, schedule_kwargs: dict | None = None) -> None:
    if schedule_kwargs is None:
        schedule_kwargs = {}
    if not isinstance(schedule_kwargs, dict):
        raise TypeError("schedule_kwargs must be a dictionary or None")

    if schedule == "exponential":
        allowed = {"gamma"}
    elif schedule == "polynomial": #also includes inverse square-root decay with b = 0.5 and a = 1. 
        allowed = {"a", "b"}
    elif schedule == "constant":
        allowed = set()
    elif schedule == "linear":
        allowed = {"end_lr"}
    elif schedule == "cosine":
        allowed = {"end_lr"}  
    else:        
        raise ValueError(f"Unsupported schedule: {schedule}. Choose from {', '.join(AVAILABLE_DECAY_POLICIES)}")
    unexpected = schedule_kwargs.keys() - allowed
    if unexpected:
        names = ", ".join(sorted(map(repr, unexpected)))
        raise ValueError(f"Unsupported {schedule} options: {names}")

    missing = allowed - schedule_kwargs.keys()
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"Missing {schedule} options: {names}")
    
    for name in  allowed & schedule_kwargs.keys():
        value = schedule_kwargs[name]
        if type(value) not in (int, float):
            raise TypeError(f"{schedule} {name} must be a number")
        if (name == "a" or name == "b") and not 0 < value < math.inf:
            raise ValueError(f"{schedule} {name} must be finite and positive")
        if name == "gamma" and not 0 < value < 1:
            raise ValueError("gamma must be between 0 and 1. ")
        if name == "end_lr" and (value < 0 or not math.isfinite(value)):
            raise ValueError("end_lr must be non negative and finite. ")
        if name == "end_lr" and value > peak_lr:
            raise ValueError("end_lr must be less than or equal peak_lr.")


def constant_schedule(peak_lr: float) -> float:
    return peak_lr

def exponential_schedule(peak_lr: float, gamma: float, k: int) -> float:
    return peak_lr * (gamma) ** k   

def polynomial_schedule(peak_lr: float, a: float, b: float, k: int) -> float : 
    return peak_lr / (1 + k * a)**b

def linear_schedule(peak_lr: float, end_lr: float, horizon: int, k: int) ->  float:
    return (peak_lr - end_lr) * (1 - k / horizon) + end_lr

def cosine_schedule(peak_lr: float, end_lr: float, horizon: int, k: int) -> float:
    return (0.5 * (peak_lr - end_lr)) * (1 + math.cos(math.pi * k/horizon)) + end_lr
        
def linear_warmup(initial_lr: float , peak_lr: float, warm_up_duration: int, k: int) -> float:
    return initial_lr + (peak_lr - initial_lr) * ( k /warm_up_duration)

AVAILABLE_DECAY_POLICIES = {
    "constant": constant_schedule,
    "exponential": exponential_schedule,
    "linear": linear_schedule,
    "polynomial": polynomial_schedule,
    "cosine": cosine_schedule,
}


class Scheduler:
    def __init__(
        self,
        config: SchedulerConfig,
        num_steps: int,
        optimizer_lr: float,
    ):
        self.config = config
        self.num_steps = num_steps
        self.peak_lr = (
            optimizer_lr if config.peak_lr is None else config.peak_lr
        )
        if type(self.num_steps) is not int: 
            raise TypeError("num_steps must be integer.")
        if self.num_steps <= 0:
            raise ValueError("num_steps must be positive.")
        if type(self.peak_lr) not in (int, float):
            raise TypeError("peak_lr must be a number.")
        if self.peak_lr <= 0 or not math.isfinite(self.peak_lr):
            raise ValueError("peak_lr must be positive and finite.")
        if self.config.warm_up and (self.peak_lr <= self.config.initial_lr):
            raise ValueError("initial_lr must be strictly less than peak_lr.")
        if self.config.warm_up and self.config.warm_up_duration >= self.num_steps:
            raise ValueError("warm_up_duration must be strictly less than num_steps.")
        _validate_schedule_kwargs(
            schedule=self.config.schedule,
            peak_lr=self.peak_lr,
            schedule_kwargs=self.config.schedule_kwargs,
        )

    def get_lr(self, step: int) -> float:
        if type(step) is not int:
            raise TypeError("step must be an integer.")
        if step < 1 or step > self.num_steps:
            raise ValueError(f"step must be in [1, {self.num_steps}]")
        warm_up_steps = self.config.warm_up_duration if self.config.warm_up else 0
        if step <= warm_up_steps:
            return linear_warmup(
                initial_lr=self.config.initial_lr,
                peak_lr=self.peak_lr,
                warm_up_duration=self.config.warm_up_duration,
                k=step - 1,
            )

        decay_step = step - warm_up_steps - 1
        schedule_fn = AVAILABLE_DECAY_POLICIES[self.config.schedule]
        if self.config.schedule == "constant":
            return schedule_fn(peak_lr=self.peak_lr)
        elif self.config.schedule == "exponential":
            return schedule_fn(
                peak_lr=self.peak_lr,
                gamma=self.config.schedule_kwargs["gamma"],
                k=decay_step,
            )
        elif self.config.schedule == "polynomial":
            return schedule_fn(
                peak_lr=self.peak_lr,
                a=self.config.schedule_kwargs["a"],
                b=self.config.schedule_kwargs["b"],
                k=decay_step,
            )
        elif self.config.schedule == "linear":
            return schedule_fn(
                peak_lr=self.peak_lr,
                end_lr=self.config.schedule_kwargs["end_lr"],
                horizon=max(1, self.num_steps - warm_up_steps - 1),
                k=decay_step,
            )
        elif self.config.schedule == "cosine":
            return schedule_fn(
                peak_lr=self.peak_lr,
                end_lr=self.config.schedule_kwargs["end_lr"],
                horizon=max(1, self.num_steps - warm_up_steps - 1),
                k=decay_step,
            )

    def get_schedule(self) -> dict[int, float]:
        return {step: self.get_lr(step) for step in range(1, self.num_steps + 1)}


@dataclass
class RuntimeConfig:
    device: str = "auto"
    is_fresh: bool = True
    checkpoint_dir: str | Path | None = None


    def __post_init__(self):
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("device must be auto, cpu, cuda or mps")

        # Resolve "auto" to an available device
        if self.device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        if type(self.is_fresh) is not bool:
            raise TypeError("is_fresh must be a boolean (True or False)") 
        if self.is_fresh == True and self.checkpoint_dir is not None:
            raise ValueError('Invalid configuration.')
        if self.is_fresh == False and self.checkpoint_dir is None:  
            raise ValueError('Invalid configuration. Provide the checkpoint_directory.')


@dataclass
class InferenceConfig:
    max_new_tokens: int = 50
    temperature: float = 1.0
    top_k: int | None = None
    eos_id: int | None = None
    greedy: bool = False
    seed: int = 42

    def __post_init__(self):
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be positive")

        if self.temperature <= 0:
            raise ValueError("temperature must be positive")

        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be positive")

        if self.eos_id is not None and self.eos_id < 0:
            raise ValueError("eos_id must be non-negative")
        if self.seed < 0:
            raise ValueError("seed must be non-negative") 
