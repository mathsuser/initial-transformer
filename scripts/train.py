# Resolve project root and corpus path from the script location
from pathlib import Path
import time
import uuid
from dataclasses import asdict
import json
import psutil
import os
import torch
from torch.utils.data import DataLoader
import warnings
from initial_transformer.config import ( ModelConfig, DataConfig, TrainingConfig, RuntimeConfig, SchedulerConfig, Scheduler)
from initial_transformer.tokenizer import tokenizer
from initial_transformer.data import NextTokenDataset, build_random_subset
from initial_transformer.model import DecoderOnlyTransformer
from initial_transformer.training import build_optimizer, train_steps
from initial_transformer.visualize import save_scheduler_history, save_training_history
from initial_transformer.checkpointing import CheckpointingManager
from initial_transformer.monitoring import (
    cpu_memory_snapshot,
    reset_accelerator_peak_memory,
    accelerator_memory_snapshot,
    parameter_breakdown,
    estimate_transformer_flops,
    estimated_flops_per_second,
    make_parameter_groups)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "tiny-shakespeare"



def _create_run_dir(base_dir: str = "runs") -> Path:

    base_path = PROJECT_ROOT / base_dir
    base_path.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:6]
    run_id = f"{ts}_{uid}"
    
    run_dir = base_path / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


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

# ==========================================
# 2. Main Execution Pipeline
# ==========================================

def main() -> None:
    # Within main() so importing the script does not create directories. 


    # Create a run repo to save the run artifacts

    run_dir = _create_run_dir()

    # 1. Load the Training, Validation and Test data: 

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


    # 2. Build the pairs (input_ids, target_ids) for training and validation

    data_config = DataConfig(
    train_fraction= dataset_metadata["train_fraction"],    
    context_length=128,
    train_stride=128,
    val_stride=128,
    micro_batch_size=4,
)

    train_dataset = NextTokenDataset(train_ids, context_length=data_config.context_length, stride=data_config.train_stride)
    validation_dataset = NextTokenDataset(validation_ids, context_length=data_config.context_length, stride=data_config.val_stride)
    test_dataset = NextTokenDataset(test_ids, context_length=data_config.context_length, stride=data_config.val_stride)
    
    
    # 3. Configure model, training, scheduler (for optimisation), and runtime parameters:
    training_config = TrainingConfig(
        optimizer_name= "Adam",
        optimizer_kwargs=  {
      "lr": 0.001,
        },
        num_steps=5000,  # Provisional value pending calibration.
        seed=42,
        train_eval_seed=42,
        train_eval_subset_size= 256,
        sampling_seed= 103,
        gradient_clipping= True,
        max_norm=0.4,
        gradient_accumulation_steps=8

    )

    model_config = ModelConfig(
        vocab_size=len(tokenizer),
        d_model=128,
        n_heads=4,
        n_layers=2,
        d_ff=512,
        max_seq_len=128,
        dropout=0.1,
    )

    schedule_config: SchedulerConfig | None = SchedulerConfig(
        schedule="cosine",
        warm_up=True,
        warm_up_duration= 300,
        peak_lr=0.001,
        initial_lr= 0.0001,
        schedule_kwargs= {"end_lr": 0.0005}
    )

    ## Check the cross-configuration constraint
    if data_config.context_length > model_config.max_seq_len:
        raise ValueError(
            "context_length cannot exceed max_seq_len"
        )

    
    runtime_config = RuntimeConfig(device="auto")

    subset_train = build_random_subset(
         subset_size=training_config.train_eval_subset_size,
         seed = training_config.train_eval_seed,
         train_dataset=train_dataset)


    # 4. Create DataLoaders for training, validation, test, and training-subset datasets
    g_shuffle = torch.Generator().manual_seed(training_config.sampling_seed)
    train_loader = DataLoader(train_dataset, batch_size=data_config.micro_batch_size, shuffle=True, generator=g_shuffle)
    validation_loader = DataLoader(validation_dataset, batch_size=data_config.micro_batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=data_config.micro_batch_size, shuffle=False)
    subset_train_loader = DataLoader( subset_train, batch_size=data_config.micro_batch_size, shuffle=False)

    # 5. Instantiate the model, setup device and move model to device


    torch.manual_seed(training_config.seed)

    model = DecoderOnlyTransformer(model_config).to(runtime_config.device)
    print(f"Model initialized with {model.parameter_count()} parameters.")

    parameter_groups = make_parameter_groups(model)

    # 6. Initialize Adam AFTER device placement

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
    
    _save_config(
        run_dir=run_dir,
        model_config=model_config,
        data_config=data_config,
        training_config=training_config,
        runtime_config=runtime_config,
        optimizer=optimizer,
        dataset_metadata=dataset_metadata,
        scheduler=scheduler,
    )

    # Instantiate the ModelCheckpoint manager
    checkpoint_manager = CheckpointingManager(model = model,
                                           optimizer = optimizer,
                                           checkpoint_dir = run_dir)

    # 7. Configure training and performance monitoring



    # Read the actual device from the model
    device = next(model.parameters()).device

    num_steps = training_config.num_steps
    log_every = training_config.log_every
    eval_every = training_config.eval_every

    # Record initial CPU memory
    process = psutil.Process(os.getpid())
    rss_before_mib = cpu_memory_snapshot(process)


    # Reset CUDA peak memory statistics
    # resets the CUDA peak-memory counters before training so that the subsequent measurements refer to the training run.
    # MPS reports current memory allocations rather than historical peaks, so there are no peak counters to reset.

    reset_accelerator_peak_memory(device)

    # 8. Train the model WITH tracking

    # 9.a Training

    history = train_steps(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        num_steps=num_steps,
        val_loader=validation_loader,
        subset_train_loader = subset_train_loader,
        log_every=log_every,
        eval_every=eval_every,
        max_val_batches=None,
        gradient_clipping=training_config.gradient_clipping,
        max_norm=training_config.max_norm,
        gradient_accumulation_steps= training_config.gradient_accumulation_steps,
        parameter_groups=parameter_groups,
        lr_schedule=lr_schedule,
        checkpoint_manager=checkpoint_manager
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

    # 9.b Checkpointing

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
            "Average training time/step" : train_seconds / num_steps,
            "Training steps/second" : num_steps / train_seconds,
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
        print(f"Average training time/step: {train_seconds / num_steps:.3f} s", file=report)
        print(f"Training steps/second: {num_steps / train_seconds:.2f}", file=report)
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
