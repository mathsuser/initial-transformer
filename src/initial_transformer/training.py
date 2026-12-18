# TODO (low priority, non-blocking):
# 1. Distinguish cumulative run-level timing and throughput metrics
#    from session-level memory measurements.
# 2. Persist the complete aggregated checkpoint duration independently
#    of checkpoint serialization to prevent underreporting after resumption.
# These limitations affect performance reporting, not computational
# correctness or training dynamics.



import torch
import math
import time 
from initial_transformer.monitoring import synchronize_device, calculate_block_gradients, calculate_block_updates
from torch.nn.utils import clip_grad_norm_ 
import torch.nn as nn 

_OPTIMIZER_CLASSES = {
    "Adam": torch.optim.Adam,
    "AdamW": torch.optim.AdamW,
    "SGD": torch.optim.SGD,
}


def _validate_optimizer_kwargs(optimizer: str, optimizer_kwargs: dict | None = None) -> None:
    if optimizer_kwargs is None:
        return
    if not isinstance(optimizer_kwargs, dict):
        raise TypeError("optimizer_kwargs must be a dictionary or None")

    if optimizer == "SGD":
        numeric_options = {"lr", "momentum", "dampening", "weight_decay"}
        boolean_options = {"nesterov", "maximize"}
        allowed = numeric_options | boolean_options
    else:
        numeric_options = {"lr", "eps", "weight_decay"}
        boolean_options = {"amsgrad", "maximize"}
        allowed = numeric_options | boolean_options | {"betas"}

    unexpected = optimizer_kwargs.keys() - allowed
    if unexpected:
        names = ", ".join(sorted(map(repr, unexpected)))
        raise ValueError(f"Unsupported {optimizer} options: {names}")

    for name in numeric_options & optimizer_kwargs.keys():
        value = optimizer_kwargs[name]
        if type(value) not in (int, float):
            raise TypeError(f"{optimizer} {name} must be a number")
        if not 0 <= value < math.inf:
            raise ValueError(f"{optimizer} {name} must be finite and non-negative")

    for name in boolean_options & optimizer_kwargs.keys():
        if not isinstance(optimizer_kwargs[name], bool):
            raise TypeError(f"{optimizer} {name} must be a boolean")

    if "betas" in optimizer_kwargs:
        betas = optimizer_kwargs["betas"]
        if not isinstance(betas, (tuple, list)) or len(betas) != 2:
            raise TypeError(f"{optimizer} betas must be a pair of numbers")
        for beta in betas:
            if type(beta) not in (int, float):
                raise TypeError(f"Each {optimizer} beta must be a number")
            if not 0 <= beta < 1:
                raise ValueError(f"Each {optimizer} beta must be in [0, 1)")



def build_optimizer(
    model: torch.nn.Module,
    optimizer: str,
    optimizer_kwargs: dict | None = None,
) -> torch.optim.Optimizer:
    if not isinstance(optimizer, str):
        raise TypeError("optimizer must be a string")
    if optimizer not in _OPTIMIZER_CLASSES:
        raise ValueError(f"Unsupported optimizer: {optimizer!r}")

    _validate_optimizer_kwargs(optimizer, optimizer_kwargs)
    options = {} if optimizer_kwargs is None else optimizer_kwargs
    optimizer_cls = _OPTIMIZER_CLASSES[optimizer]
    return optimizer_cls(model.parameters(), **options)


def _validate_schedule_behavior(lr_schedule: dict[int, float] | None, num_steps: int) -> None:
    if lr_schedule is None:
        return
    if not isinstance(lr_schedule, dict):
        raise TypeError("lr_schedule must be a dictionary or None")

    for step in lr_schedule:
        if type(step) is not int:
            raise TypeError("lr_schedule steps must be integers")
    if len(lr_schedule) != num_steps or any(step < 1 or step > num_steps for step in lr_schedule):
        raise ValueError(f"lr_schedule must cover every step from 1 to {num_steps}")

    for step, lr in lr_schedule.items():
        if type(lr) not in (int, float):
            raise TypeError(f"lr_schedule learning rate at step {step} must be a number")
        if not 0 <= lr < math.inf:
            raise ValueError(f"lr_schedule learning rate at step {step} must be finite and non-negative")


def train_steps(
    model,
    train_loader,
    optimizer,
    num_steps,
    history,
    start_step: int = 1,
    val_loader=None,
    subset_train_loader = None,
    log_every=10,
    eval_every=50,
    max_val_batches=None,
    gradient_clipping = False, 
    max_norm = 1.0,
    gradient_accumulation_steps: int = 1,
    parameter_groups: dict[str, list[nn.Parameter]] | None = None,
    lr_schedule: dict[int, float]| None = None,
    bestmodel_checkpoint_manager = None,
    resumable_checkpoint_manager = None
) -> dict:
    # Detect the device on which the model resides
    device = next(model.parameters()).device

    # Validate schedule behavior:
    _validate_schedule_behavior(lr_schedule, num_steps)

    model.train()


    if history["train_tokens_seen"] == []:
        tokens_seen = 0
    else:
        tokens_seen = history["train_tokens_seen"][-1]
    iterator = iter(train_loader)

    # To measure training, validation and training-subset evaluation independently on MPS, each category needs its own timing boundaries.
    synchronize_device(device)
    train_block_start = time.perf_counter()
    
    for step in range(start_step, num_steps + 1):
        micro_batches = {
            "n_tokens": [],
            "batches": []
        }
        for k in range(gradient_accumulation_steps):
            try: 
                batch = next(iterator)
                x, y = batch
                micro_batches["n_tokens"].append(y.numel())
                micro_batches["batches"].append(batch)
            except StopIteration:
                try: 
                    iterator = iter(train_loader)
                    if micro_batches["batches"]:
                        break
                    else: 
                        batch = next(iterator)
                        x, y = batch
                        micro_batches["batches"].append(batch)
                        micro_batches["n_tokens"].append(y.numel())
                except StopIteration as exc:
                    raise ValueError(
                                    f"train_loader could not supply a batch at step {step}. "
                                    "Provide enough batches for num_steps or a loader that can restart."
                                ) from exc

        # 3. Optimization
        optimizer.zero_grad(set_to_none=True) # Clears existing gradients 
        # for x, y in micro_batches:

            # Transfer micro-batch to device
            # Forward pass
            # Check loss validity
            
            # Backward pass
            # Accumulate loss for reporting
        M_k = sum(micro_batches["n_tokens"])
        if M_k == 0:
            raise ValueError("The accumulated batches contain no target tokens.")

        loss_sum = 0.0

        for n_tokens, batch in zip(
            micro_batches["n_tokens"],
            micro_batches["batches"],
            strict=True,
        ):
            x, y = batch
            x, y = x.to(device), y.to(device)

            _, loss = model(x, y) # returns a standard torch.Tensor object (specifically, a 0-dimensional scalar tensor).

            if not torch.isfinite(loss).item():
                raise ValueError(f"Loss is NaN or Inf at step {step}.")

            (loss * (n_tokens / M_k)).backward() # Computes and accumulates gradients for the scaled loss in param.grad
            loss_sum += loss.detach().item() * n_tokens # when the tensor resides on an accelerator such as MPS or CUDA, .item() requires synchronisation to make its scalar value available to Python.

        mean_loss = loss_sum / M_k  # to report downstream

        # Check finite gradient norm before clipping (recalculate gradients independently from eval)

        gradients = [
            p.grad for p in model.parameters()
            if p.grad is not None
        ]
        grad_norm = torch.nn.utils.get_total_norm(
                gradients,
                norm_type=2.0
            ).item()
        if not torch.isfinite(torch.tensor(grad_norm)):
            raise ValueError(f"Gradient norm is NaN or Inf at step {step}.")

        # Periodic gradient norm tracking
        if eval_every is not None and (
            step % eval_every == 0 or step == num_steps
        ):

            history["grad_norm"].append(grad_norm)
            history["grad_steps"].append(step)
            if parameter_groups: 
            # Calculate block-wise gradient norms:

                block_gradients = calculate_block_gradients(parameter_groups=parameter_groups)
                history["block-wise-gradients"].append(block_gradients)
                parameter_groups_before = {
                    comp: [p.detach().clone() for p in params]
                    for comp, params in parameter_groups.items()
                }

        # Potential Refactoring of the gradiant calculation
        if gradient_clipping:
            clip_grad_norm_(model.parameters(), max_norm=max_norm)

            if eval_every is not None and (
                        step % eval_every == 0 or step == num_steps
                    ):
                gradients = [
                                    p.grad for p in model.parameters()
                                    if p.grad is not None
                                ]
                
                grad_norm = torch.nn.utils.get_total_norm(
                                        gradients,
                                        norm_type=2.0
                                    ).item()
                
                history["grad_norm-post-clipping"].append(grad_norm) 
                if parameter_groups:
                    block_gradients_post_clipping = calculate_block_gradients(parameter_groups=parameter_groups)

                    history["block-wise-gradients-post-clipping"].append(block_gradients_post_clipping)
                    
                    
        if lr_schedule is not None:
            current_lr = lr_schedule[step]
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr
            history["lr_scheduler"].append(current_lr)  # Record the used lr  

            

        optimizer.step() 	# Updates model parameters and, where applicable, optimizer state
        
        if eval_every is not None and (
                    step % eval_every == 0 or step == num_steps
                ):
            if parameter_groups:
                block_updates = calculate_block_updates(
                        parameter_groups_before,
                        parameter_groups
                        )

                history["block-updates"].append(block_updates)

                del parameter_groups_before

        
        # 4. Record training loss
        train_loss = mean_loss
        history["train_loss"].append(train_loss)


        # 5. Count processed training tokens
        
        tokens_seen += M_k

        history["train_tokens_seen"].append(tokens_seen)

        # 6. Print training progress
        if step == 1 or step % log_every == 0 or step == num_steps:
            print(
                f"Step {step:>4}/{num_steps}: "
                f"loss={train_loss:.4f}, "
                f"tokens_seen={tokens_seen:,}"
            )

        
        should_evaluate = (
            val_loader is not None
            and eval_every is not None
            and (step % eval_every == 0 or step == num_steps)
        )
        should_save_checkpoint = (
            resumable_checkpoint_manager is not None
            and step % resumable_checkpoint_manager.save_every == 0
        )
        checkpoint_elapsed = 0.0

        # End the training block before evaluation or checkpointing
        if should_evaluate or should_save_checkpoint or step == num_steps:

            synchronize_device(device)

            block_elapsed = time.perf_counter() - train_block_start

            history["train_block_seconds"].append(block_elapsed)
            history["train_block_end_steps"].append(step)

        # 7. Periodic evaluation
        if should_evaluate:

            # Validation timing
            val_start = time.perf_counter()

            val_loss = evaluate(
                model,
                val_loader,
                max_batches=max_val_batches
            )

            synchronize_device(device)

            val_elapsed = time.perf_counter() - val_start

            history["val_eval_seconds"].append(val_elapsed)

            history["val_loss"].append(val_loss)
            history["val_perplexity"].append(math.exp(val_loss))
            history["val_steps"].append(step)
            history["val_tokens_seen"].append(tokens_seen)

            
            # Checkpointing step: 
            
            if bestmodel_checkpoint_manager is not None:
                checkpoint_start = time.perf_counter()

                bestmodel_checkpoint_manager.save_checkpoint(
                    step=step,
                    val_loss=val_loss,
                )

                checkpoint_elapsed += time.perf_counter() - checkpoint_start
            
            
            # Fixed training-subset evaluation timing
            if subset_train_loader is not None:

                eval_train_start = time.perf_counter()

                eval_train_loss = evaluate(
                    model,
                    subset_train_loader
                )

                synchronize_device(device)

                eval_train_elapsed = time.perf_counter() - eval_train_start

                history["eval_train_seconds"].append(eval_train_elapsed)
                history["eval_train_loss"].append(eval_train_loss)

            print(
                f"Validation at step {step}: "
                f"val_loss={val_loss:.4f}"
            )

            
        # Record one checkpoint duration per step, including both checkpoint managers.
        if (should_evaluate and bestmodel_checkpoint_manager is not None) or should_save_checkpoint:
            history["checkpoint_seconds"].append(checkpoint_elapsed)

        # Save training state:
        if should_save_checkpoint:
            checkpoint_start = time.perf_counter()
            resumable_checkpoint_manager.save_checkpoint(
                step=step
            )
            synchronize_device(device)
            history["checkpoint_seconds"][-1] += time.perf_counter() - checkpoint_start

        # Start the next training block
        if (should_evaluate or should_save_checkpoint) and step < num_steps:
            train_block_start = time.perf_counter()
    return history


@torch.no_grad() # or @torch.inference_mode()
def evaluate(model, loader, max_batches=None):


    was_training = model.training
    device = next(model.parameters()).device

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    try:
        for batch_idx, (x, y) in enumerate(loader):

            if max_batches is not None and batch_idx >= max_batches:
                break

            x, y = x.to(device), y.to(device)

            _, loss = model(x, y)

            # Non-padded architecture: all target positions are valid
            n_tokens = y.numel()

            total_loss += float(loss) * n_tokens
            total_tokens += n_tokens

        

    finally:
        model.train(was_training)

    if total_tokens == 0:
                raise ValueError("Validation loader is empty.")
    
    return (
        total_loss / total_tokens

    )
