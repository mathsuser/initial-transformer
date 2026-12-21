# Resolve project root and corpus path from the script location
from pathlib import Path
import time
import uuid
from dataclasses import asdict
import json
import yaml
import psutil
import hashlib
import os
import torch
from torch.utils.data import DataLoader
from torchdata.stateful_dataloader import StatefulDataLoader
import warnings
from initial_transformer.config import ( ModelConfig, DataConfig, TrainingConfig, RuntimeConfig, SchedulerConfig, Scheduler)
from initial_transformer.tokenizer import tokenizer
from initial_transformer.data import NextTokenDataset, build_random_subset
from initial_transformer.model import DecoderOnlyTransformer
from initial_transformer.training import build_optimizer, train_steps
from initial_transformer.visualize import save_scheduler_history, save_training_history
from initial_transformer.checkpointing import BestModelCheckpointingManager, ResumableCheckpointManager
from initial_transformer.monitoring import (
    cpu_memory_snapshot,
    reset_accelerator_peak_memory,
    accelerator_memory_snapshot,
    parameter_breakdown,
    estimate_transformer_flops,
    estimated_flops_per_second,
    make_parameter_groups)
import argparse
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "tiny-shakespeare"
BASELINE_CONFIG_PATH = Path(PROJECT_ROOT / "configs" / "development_baseline.yaml")


def _load_config(config_path: str | Path = BASELINE_CONFIG_PATH) -> dict:
    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)    
    return config    

def _validate_config(config: dict):
    if not isinstance(config, dict):
        raise TypeError(f"Loaded configuration must be a dictionary, got {type(config).__name__}.")
    expected_keys = set(["runtime", "data", "model", "training", "scheduler"])
    actual_keys = set(config.keys())
    unexpected = actual_keys - expected_keys
    missing = expected_keys - actual_keys
    if missing or unexpected:
        raise ValueError(f"Missing keys: {missing}. Unexpected keys: {unexpected}.")    
    for key in config: 
        if key == "scheduler":
            if not isinstance(config[key], (dict, type(None))):
                raise TypeError(f"{key} must be a dictionary or None, got {type(config[key]).__name__}.")
        else: 
            if not isinstance(config[key], dict):
                raise TypeError(f"{key} must be a dictionary, got {type(config[key]).__name__}.")


def _parse_json_dict(value: str) -> dict:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("Expected a JSON object.")
    return parsed

def _create_run_dir(base_dir: str = "runs") -> Path:

    base_path = PROJECT_ROOT / base_dir
    base_path.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:6]
    run_id = f"{ts}_{uid}"
    
    run_dir = base_path / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir

def _validate_run_dir(run_dir: str | Path ) ->  Path:
    run_dir = Path(run_dir)
    if not run_dir.is_dir(): 
        raise FileNotFoundError(f"{run_dir} is not found.")
    
    available_checkpoints = list(run_dir.glob("resumable_checkpoint_step_*.pt"))
    if not available_checkpoints:
        raise FileNotFoundError("No resumable checkpoint found.")
    checkpoints = sorted(
                    available_checkpoints,
                    key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
                    reverse=True,
                )
    return checkpoints[0]

def _hash_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def _load_dataset(path_to_file: str | Path):
    path = Path(path_to_file)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    return torch.load(path, weights_only=True)


def _save_config(
    run_dir: Path,
    model_config: ModelConfig,
    data_config: DataConfig,
    training_config: TrainingConfig,
    runtime_config: RuntimeConfig,
    optimizer: torch.optim.Optimizer,
    dataset_metadata: dict,
    dataset_hashes: dict,
    scheduler: Scheduler | None = None,
) -> Path:
    config = {
        "model": asdict(model_config),
        "data": asdict(data_config),
        "training": asdict(training_config),
        "runtime": asdict(runtime_config),
        "optimizer": {
            "name": type(optimizer).__name__,
            "optimizer_kwargs": optimizer.defaults,
        },
        "dataset": dataset_metadata,
        "dataset_hashes": dataset_hashes,
    }
    if scheduler is not None:
        config["scheduler"] = {
            **asdict(scheduler.config),
            "resolved_peak_lr": scheduler.peak_lr,
        }

    config_path = run_dir / "config.json"
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)
        file.write("\n")

    return config_path

def _save_model_profile(run_dir: Path, model: torch.nn.Module, flops : dict) -> Path:

    model_profile = {
        
        "parameter_count": model.parameter_count(),
        "parameter_breakdown": parameter_breakdown(model),
        "estimated_total_forward_FLOPs": flops['forward_total']
    }
    model_profile_path = run_dir / "model_profile.json"
    with model_profile_path.open("w", encoding="utf-8") as file:
        json.dump(model_profile, file, ensure_ascii=False, indent=2)
        file.write("\n")
    
    return model_profile_path


def parse_cli_args() ->argparse.Namespace:
    parser = argparse.ArgumentParser(
            description="Train a model using YAML configuration and CLI overrides.",
            epilog=(
            "Fresh mode: CLI overrides YAML; omitted options preserve YAML. "
            "Resume mode: restores saved configuration and checkpoint state; requires "
            "--run-dir, disallows training overrides, and requires a matching device. "
            "Scheduler mode is omitted by default. 'enable' replaces scheduler settings "
            "using the documented activation defaults; 'disable' sets the scheduler to "
            "none. Scheduler fields require a scheduler mode. Dictionary arguments use "
            "JSON objects."
            ),
    )
    parser.add_argument(
        "--mode",
        default="fresh",
        choices=["fresh", "resume"],
        help="Training mode (default: fresh).",
    )
    parser.add_argument(
        "--run-dir",
        help=( "Fresh mode: base output directory relative to the project root "
            "(default: runs). Resume mode: existing run directory (required).")
        )
    parser.add_argument("--config", 
                        type = Path, 
                        default=None, 
                        help=("Path to YAML configuration file (default: development_baseline.yaml)."
                              "Prohibited in resume mode; YAML is loaded from the configs directory."))
    parser.add_argument(
        "--device",
        default=None,
        choices=["cpu", "cuda", "mps", "auto"],
        help="Runtime device override. Omit to use YAML; auto selects the default device.",
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=None,
        help="Data micro-batch size override. Omit to use YAML.",
    )
    parser.add_argument(
        "--optimizer-name",
        default=None,
        choices=["SGD", "Adam", "AdamW"],
        help="Optimizer type override. Omit to use YAML.",
    )
    parser.add_argument(
        "--optimizer-kwargs",
        type=_parse_json_dict,
        default=None,
        metavar="JSON",
        help="Optimizer options as a JSON object; supplied keys override YAML keys.",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Number of training steps override. Omit to use YAML.",
    )
    parser.add_argument(
        "--gradient-clipping",
        default=None,
        choices=["true", "false"],
        metavar="{true,false}",
        help="Enable or disable gradient clipping. Omit to use YAML.",
    )
    parser.add_argument(
        "--max-norm",
        type=float,
        default=None,
        help="Gradient clipping maximum norm override. Omit to use YAML.",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=None,
        help="Gradient accumulation steps override. Omit to use YAML.",
    )
    parser.add_argument(
        "--scheduler-mode",
        default=None,
        choices=["enable", "disable"],
        help="Enable a new scheduler configuration or disable scheduling. Omit to preserve YAML.",
    )
    parser.add_argument(
        "--schedule",
        default=None,
        choices=["constant", "exponential", "linear", "polynomial", "cosine"],
        help="Decay policy used when enabling a scheduler; CLI activation default: cosine.",
    )
    parser.add_argument(
        "--schedule-kwargs",
        type=_parse_json_dict,
        default=None,
        metavar="JSON",
        help="Scheduler options as a JSON object. When enabling, replaces CLI defaults; "
        'cosine defaults to {"end_lr": 0.00001}.',
    )
    parser.add_argument(
        "--warm-up",
        default=None,
        choices=["true", "false"],
        metavar="{true,false}",
        help="Enable or disable scheduler warm-up; CLI activation default: true.",
    )
    parser.add_argument(
        "--warm-up-duration",
        type=int,
        default=None,
        help="Warm-up steps when enabling a scheduler; CLI activation default: 10.",
    )
    parser.add_argument(
        "--initial-lr",
        type=float,
        default=None,
        help="Warm-up initial learning rate when enabling a scheduler; "
        "CLI activation default: 0.00001.",
    )
    parser.add_argument(
        "--peak-lr",
        type=float,
        default=None,
        help="Scheduler peak learning rate; when enabling, defaults to optimizer LR.",
    )

    args = parser.parse_args()

    # Validation of parsed arguments

    
    if args.mode == "resume":
        if args.run_dir is None: 
            parser.error("--run-dir must be provided in resume mode.")
        else:
            for arg, value in vars(args).items():
                if arg not in ["mode", "run_dir", "device"] and value is not None:
                    flag = "--" + arg.replace("_", "-")
                    parser.error(f"{flag} must not be supplied in resume mode.")
            
    
    return args


def _resolve_cli_overrides(
    config: dict,
    args: argparse.Namespace,
) -> None:

    # Resolve CLI overrides against the YAML configuration.

    # Runtime override
    if args.device is not None:
        config["runtime"]["device"] = args.device

    # Data override
    if args.micro_batch_size is not None:
        config["data"]["micro_batch_size"] = args.micro_batch_size

    # Training scalar overrides
    for override in [
        "optimizer_name",
        "num_steps",
        "max_norm",
        "gradient_accumulation_steps",
    ]:
        override_value = getattr(args, override)
        if override_value is not None:
            config["training"][override] = override_value

    # Gradient clipping boolean conversion
    if args.gradient_clipping is not None:
        config["training"]["gradient_clipping"] = (
            args.gradient_clipping == "true"
        )

    # Optimizer dictionary merging
    optimizer_kwargs_override = args.optimizer_kwargs

    if optimizer_kwargs_override is not None:
        if (
            "optimizer_kwargs" not in config["training"]
            or config["training"]["optimizer_kwargs"] is None
        ):
            config["training"]["optimizer_kwargs"] = {}

        elif not isinstance(config["training"]["optimizer_kwargs"], dict):
            raise TypeError("optimizer_kwargs must be a dictionary.")

        config["training"]["optimizer_kwargs"].update(
            optimizer_kwargs_override
        )

    # Scheduler mode validation
    scheduler_fields = [
        "schedule",
        "schedule_kwargs",
        "warm_up",
        "warm_up_duration",
        "initial_lr",
        "peak_lr",
    ]

    if args.scheduler_mode != "enable" and any(
        getattr(args, field) is not None
        for field in scheduler_fields
    ):
        raise ValueError(
            "Scheduler fields require --scheduler-mode enable."
        )

    # Scheduler resolution
    if args.scheduler_mode is None:
        # Preserve the YAML scheduler configuration.
        pass

    elif args.scheduler_mode == "disable":
        config["scheduler"] = None

    elif args.scheduler_mode == "enable":
        # Replace the YAML scheduler with activation defaults.
        config["scheduler"] = {
            "schedule": "cosine",
            "schedule_kwargs": {},
            "warm_up": True,
            "warm_up_duration": 10,
            "initial_lr": 0.00001,
            "peak_lr": None,
        }

        # Apply scalar overrides.
        for override in [
            "schedule",
            "warm_up_duration",
            "initial_lr",
            "peak_lr",
        ]:
            override_value = getattr(args, override)
            if override_value is not None:
                config["scheduler"][override] = override_value

        # Warm-up boolean conversion.
        if args.warm_up is not None:
            config["scheduler"]["warm_up"] = (
                args.warm_up == "true"
            )

        # Resolve schedule_kwargs based on the effective schedule.
        if args.schedule_kwargs is not None:
            config["scheduler"]["schedule_kwargs"] = args.schedule_kwargs

        elif config["scheduler"]["schedule"] == "cosine":
            config["scheduler"]["schedule_kwargs"] = {
                "end_lr": 0.00001
            }

# ==========================================
# 2. Main Execution Pipeline
# ==========================================

def main() -> None:
    # 1. Parse and validate execution inputs
    args = parse_cli_args()

    
     # 2. Resolve configuration and run location and the runtime configuration

    is_fresh = True
    if args.mode == "fresh":
        # Load and validate YAML.
        if args.config is not None: 
            config = _load_config(args.config)
        else: 
            config = _load_config()
        _validate_config(config=config)
        _resolve_cli_overrides(config=config, 
                               args = args)


        base_dir = Path("runs")
        if args.run_dir is not None:
            base_dir = Path(args.run_dir)
        # Resolve the run location. 
        
        run_dir = _create_run_dir(base_dir)   
        # Instantiate the runtime config
        runtime_config = RuntimeConfig(**config["runtime"], 
                                               is_fresh=is_fresh,
                                               checkpoint_dir=None) 
            
    else:
        is_fresh = False
        # Load and validate persisted JSON.
        checkpoint_dir = Path(args.run_dir)
        with (checkpoint_dir / "config.json").open(encoding="utf-8") as file:
            saved_config = json.load(file) 
        # Instantiate the runtime config  


        saved_config["runtime"]["is_fresh"] = False
        saved_config["runtime"]["checkpoint_dir"] = checkpoint_dir

        if args.device is not None:
            saved_config["runtime"]["device"] = args.device

        runtime_config = RuntimeConfig(**saved_config["runtime"])


        run_dir = checkpoint_dir
        checkpoint_file = _validate_run_dir(runtime_config.checkpoint_dir)  

    # 2. Calculate the dataset hashes for integrity verification, Load the Training, Validation and Test data: 

    dataset_hashes = {
            "Training": _hash_file(DEFAULT_DATA_DIR / "Training.pt"),
            "Validation": _hash_file(DEFAULT_DATA_DIR / "Validation.pt"),
            "Test": _hash_file(DEFAULT_DATA_DIR / "Test.pt"),
        }

    splits = {
    "Training": _load_dataset(DEFAULT_DATA_DIR/ "Training.pt"),
    "Validation": _load_dataset(DEFAULT_DATA_DIR/ "Validation.pt"),
    "Test": _load_dataset(DEFAULT_DATA_DIR/ "Test.pt"),
}
    train_ids = splits["Training"]
    validation_ids = splits["Validation"]
    test_ids = splits["Test"]
    metadata_path = DEFAULT_DATA_DIR / "metadata.json"
    if not metadata_path.is_file():
        warnings.warn(
            f"Dataset metadata file not found; saving empty dataset metadata: {metadata_path}",
            RuntimeWarning,
            stacklevel=2,
        )
        dataset_metadata = {}
    else:
        with metadata_path.open(encoding="utf-8") as file:
            dataset_metadata = json.load(file)


    # 3. Resolve the configurations for fresh and resumed training

    if runtime_config.is_fresh:
        
        # Data configuration

        data_config = DataConfig(**config["data"], 
                                 train_fraction= dataset_metadata["train_fraction"])

        # Model configuration

        model_config = ModelConfig(**config["model"], 
                                   vocab_size=len(tokenizer))


        # Training configuration including scheduler

        training_config = TrainingConfig(**config["training"])


        scheduler_options = config["scheduler"]
        schedule_config = (
            SchedulerConfig(**scheduler_options)
            if scheduler_options is not None
            else None
        )
        

    else:
        data_config = DataConfig(**saved_config["data"])
        model_config = ModelConfig(**saved_config["model"])
        training_config = TrainingConfig(**saved_config["training"])
        loaded_dataset_hashes = saved_config["dataset_hashes"]

        # Verify if the correct datasets are uploaded: 

        if dataset_hashes.keys() != loaded_dataset_hashes.keys():
            raise ValueError("Dataset split mismatch.")

        for split, hash_value in dataset_hashes.items():
            if loaded_dataset_hashes[split] != hash_value:
                raise ValueError(
                    f"Dataset hash mismatch for {split}. "
                    f"Expected: {loaded_dataset_hashes[split]}, "
                    f"Found: {hash_value}"
                )

        schedule_config = None
        if "scheduler" in saved_config:
            scheduler_options = saved_config["scheduler"].copy()
            resolved_peak_lr = scheduler_options.pop("resolved_peak_lr", None)
            if resolved_peak_lr is not None:
                scheduler_options["peak_lr"] = resolved_peak_lr
            schedule_config = SchedulerConfig(**scheduler_options)

    ## Check the cross-configuration constraint
    if data_config.context_length > model_config.max_seq_len:
        raise ValueError(
            "context_length cannot exceed max_seq_len"
        )

    # 4. Build the datasets using the resolved configurations

    train_dataset = NextTokenDataset(train_ids, context_length=data_config.context_length, stride=data_config.train_stride)
    validation_dataset = NextTokenDataset(validation_ids, context_length=data_config.context_length, stride=data_config.val_stride)
    test_dataset = NextTokenDataset(test_ids, context_length=data_config.context_length, stride=data_config.val_stride)


    # 6. Training Instantiation: Need to distinguish two modes: Fresh and Resume

    # a. Build the DataLoaders: 

    subset_train = build_random_subset(
        subset_size=training_config.train_eval_subset_size,
        seed = training_config.train_eval_seed,
        train_dataset=train_dataset)


    g_shuffle = torch.Generator().manual_seed(training_config.sampling_seed)
    train_loader = StatefulDataLoader(train_dataset, batch_size=data_config.micro_batch_size, shuffle=True, generator=g_shuffle)
    validation_loader = DataLoader(validation_dataset, batch_size=data_config.micro_batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=data_config.micro_batch_size, shuffle=False)
    subset_train_loader = DataLoader( subset_train, batch_size=data_config.micro_batch_size, shuffle=False)


    # b. Instantiate the model, setup device and move model to device


    torch.manual_seed(training_config.seed)

    model = DecoderOnlyTransformer(model_config).to(runtime_config.device)
    print(f"Model initialized with {model.parameter_count()} parameters.")

    parameter_groups = make_parameter_groups(model)  



    # c. Initialize Adam AFTER device placement

    optimizer = build_optimizer(
        model,
        training_config.optimizer_name,
        training_config.optimizer_kwargs,
    )
    scheduler = None
    lr_schedule = None
    if schedule_config is not None:
        scheduler = Scheduler(
            config=schedule_config,
            optimizer_lr=optimizer.defaults["lr"],
            num_steps=training_config.num_steps,
        )
        lr_schedule = scheduler.get_schedule()


    # d. Initialise the training output container:

    history = {
        "train_loss": [],
        "eval_train_loss": [],
        "train_tokens_seen": [],
        "val_loss": [],
        "val_perplexity": [], # Perplexity is defined to be exponential of loss on validation set
        "val_steps": [],
        "val_tokens_seen": [],
        "grad_norm": [],
        "grad_steps": [], # Separate grad_steps becomes useful only when we want to measure gradients at a different frequency or independently of validation.
        "train_block_end_steps": [],
        "train_block_seconds": [],
        "val_eval_seconds": [],
        "eval_train_seconds": [],
        "block-wise-gradients": [],
        "block-updates": [],
        "block-wise-gradients-post-clipping": [],
        "grad_norm-post-clipping": [],
        "lr_scheduler": [],
        "checkpoint_seconds": [],
    }



    # e. Instantiate the ModelCheckpoint managers: best-model checkpointer and resumable checkpointer
    
    bestmodel_checkpoint_manager = BestModelCheckpointingManager(model = model,
                                       optimizer = optimizer,
                                       checkpoint_dir = run_dir)
    resumable_checkpoint_manager = ResumableCheckpointManager(model=model,
                                                         optimizer=optimizer,
                                                         data_loader=train_loader,
                                                         sampling_generator=g_shuffle,
                                                         history = history,
                                                         lr_schedule=lr_schedule,
                                                         device = runtime_config.device,
                                                         checkpoint_dir=run_dir,
                                                         save_every=training_config.save_every,
                                                         keep_last_k=training_config.keep_last_k, 
                                                         bestmodel_checkpoint_manager=bestmodel_checkpoint_manager
                                                        
                                                         )

    
    

    # g. Read the actual device from the model
    device = next(model.parameters()).device



    
    # 7. Load the checkpoint if resume mode:

    if runtime_config.is_fresh:
        # Save the configuration
        start_step = 1

        # f. Save the config
            
        _save_config(
                run_dir=run_dir,
                model_config=model_config,
                data_config=data_config,
                training_config=training_config,
                runtime_config=runtime_config,
                optimizer=optimizer,
                dataset_metadata=dataset_metadata,
                scheduler=scheduler,
                dataset_hashes=dataset_hashes
            )
        
    else:
        start_step = resumable_checkpoint_manager.load_checkpoint(
            checkpoint_file
        )
    
    
    # 8.a Record initial CPU memory (Pre training)
    process = psutil.Process(os.getpid())
    rss_before_mib = cpu_memory_snapshot(process)


    # 8.b Reset CUDA peak memory statistics
    # resets the CUDA peak-memory counters before training so that the subsequent measurements refer to the training run.
    # MPS reports current memory allocations rather than historical peaks, so there are no peak counters to reset.

    reset_accelerator_peak_memory(device)
    

    # 9.a Training

    history = train_steps(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        num_steps=training_config.num_steps,
        history=history,
        start_step=start_step,
        val_loader=validation_loader,
        subset_train_loader = subset_train_loader,
        log_every=training_config.log_every,
        eval_every=training_config.eval_every,
        max_val_batches=None,
        gradient_clipping=training_config.gradient_clipping,
        max_norm=training_config.max_norm,
        gradient_accumulation_steps= training_config.gradient_accumulation_steps,
        parameter_groups=parameter_groups,
        lr_schedule=lr_schedule,
        bestmodel_checkpoint_manager=bestmodel_checkpoint_manager,
        resumable_checkpoint_manager=resumable_checkpoint_manager

    )
    history_path = run_dir / "history.json"
    with history_path.open("w", encoding="utf-8") as file : 
        json.dump(history, file, ensure_ascii= False, indent=2)
        file.write("\n")

    print(f"Training history saved to :{history_path}")
    # Record final CPU memory
    rss_after_mib = cpu_memory_snapshot(process) # Measuring process memory rss stands for resident set size

    # Record the accelerator memory 
    accelerator_memory = accelerator_memory_snapshot(device)

    # 9.b Checkpointing at the end of training

    # Construct and resolve the checkpoint path

    ckpt = run_dir / "trained_decoder.pt"   

    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": asdict(model_config)
        },
        ckpt
    )

    
    
    print(f"Trained model loaded to : {ckpt}")
    
    # 10. Report and Save training performance

    # Collect metrics:

    # Training metrics
    train_losses = history["train_loss"]
    tokens_seen = history["train_tokens_seen"]
    eval_train_losses = history["eval_train_loss"]
    val_losses = history["val_loss"]

    train_seconds = sum(history["train_block_seconds"])
    val_seconds = sum(history["val_eval_seconds"])
    eval_train_seconds = sum(history["eval_train_seconds"])
    checkpoint_seconds = sum(history["checkpoint_seconds"])
    measured_seconds = train_seconds + val_seconds + eval_train_seconds + checkpoint_seconds

    grad_norm_by_step = dict(zip(history["grad_steps"], history["grad_norm"]))


    # FLOPs and computational workload    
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

    _save_model_profile(run_dir= run_dir, model=model, flops= flops)
    
    runtime_metrics = {
        "Device": str(device), 

        "Execution time": {
            
            "Total measured time": measured_seconds,
            "Training time": train_seconds, 
            "Validation time": val_seconds,
            "Training-subset evaluation time": eval_train_seconds
            
            },

       "Training-Only Throughput": {
            "Average training time/step" : train_seconds / training_config.num_steps,
            "Training steps/second" : training_config.num_steps / train_seconds,
            "Training tokens/second" : tokens_seen[-1] / train_seconds
           
       },

        
        "CPU memory": {
            "Before Training RSS (MiB)": rss_before_mib,
            "After Training RSS (MiB)": rss_after_mib},


        "Accelerator memory": accelerator_memory,  

        "Computational Workload": {

            "Forward FLOPs per sequence" : flops['forward_total'], 
            "Total estimated training FLOPs" : total_training_flops,
            "Estimated achieved TFLOP/s" : flops_per_second / 1e12

        }

    }

    runtime_metrics_path = run_dir / "runtime_metrics.json"

    with runtime_metrics_path.open("w", encoding="utf-8") as file:
        json.dump(runtime_metrics, file, ensure_ascii=False, indent=2)
        file.write("\n")

    print(f"Performance metrics saved to: {runtime_metrics_path}")


    report_path = run_dir / "report.txt"
    with open(report_path, "w", encoding="utf-8") as report:
        print("--- Training Performance ---", file=report)
        print(f"Device: {device}", file=report)
        print("\n--- Training metrics ---", file=report)
        print(f"Initial training loss: {train_losses[0]:.4f}", file=report)
        print(f"Final training loss: {train_losses[-1]:.4f}", file=report)
        print(f"Total training token positions: {tokens_seen[-1]:,}", file=report)
        print(f"Final validation loss: {val_losses[-1]:.4f}", file=report)
        print(f"Final training-evaluation loss: {eval_train_losses[-1]:.4f}", file=report)

        print("\n--- Memory metrics ---", file=report)
        print(f"\nCPU RSS before: {rss_before_mib :.1f} MiB", file=report)
        print(f"CPU RSS after: {rss_after_mib :.1f} MiB", file=report)
        for metric, value in accelerator_memory.items():
            print(f"{metric}: {value:.1f} MiB", file=report)

        print("\n--- Execution time  & Training-Only Throughput ---", file=report)

        # Execution durations
        print(f"Total measured time: {measured_seconds:.2f} s", file=report)
        print(f"Training time: {train_seconds:.3f} s", file=report)
        print(f"Validation time: {val_seconds:.3f} s", file=report)
        print(f"Training-subset evaluation time: {eval_train_seconds:.3f} s", file=report)

        # Training-only throughput
        print(f"Average training time/step: {train_seconds / training_config.num_steps:.3f} s", file=report)
        print(f"Training steps/second: {training_config.num_steps / train_seconds:.2f}", file=report)
        print(f"Training tokens/second: {tokens_seen[-1] / train_seconds:.2f}", file=report)

        print("\n--- Validation History ---", file=report)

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
                f"Gradient norm: {grad_norm_text}",
                file=report,
            )

        print("\n--- Computational workload ---", file=report)

        print(f"Forward FLOPs per sequence: {flops['forward_total']:.3e}", file=report)
        print(f"Total estimated training FLOPs: {total_training_flops:.3e}", file=report)
        print(f"Estimated achieved TFLOP/s: {flops_per_second / 1e12:.3f}", file=report)

    print(f"Summary report saved to: {report_path}")
   
    figure_path  = run_dir / "training_metrics_plots.png"
    save_training_history(history, figure_path)
    print(f"Figure saved to: {figure_path}")
    if lr_schedule is not None:
        scheduler_figure_path = run_dir / "scheduler_loss_plots.png"
        save_scheduler_history(history, scheduler_figure_path)
        print(f"Scheduler figure saved to: {scheduler_figure_path}")


# ==========================================
# 3. Entry Point Guard
# ==========================================

if __name__ == "__main__":
    main()
