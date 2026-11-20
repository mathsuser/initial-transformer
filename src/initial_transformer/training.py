
import torch
import math


def train_steps(
    model,
    loader,
    optimizer,
    num_steps,
    val_loader=None,
    subset_train_loader = None,
    log_every=10,
    eval_every=50,
    max_val_batches=None
):
    # Detect the device on which the model resides
    device = next(model.parameters()).device

    model.train()

    history = {
        "train_loss": [],
        "eval_train_loss": [],
        "train_tokens_seen": [],
        "val_loss": [],
        "val_perplexity": [], # Perplexity is defined to be exponential of loss on validation set
        "val_steps": [],
        "val_tokens_seen": [],
        "grad_norm": [],
        "grad_steps": [] # Separate grad_steps becomes useful only when we want to measure gradients at a different frequency or independently of validation.
    }

    tokens_seen = 0
    iterator = iter(loader)

    for step in range(1, num_steps + 1):

        # 1. Retrieve next batch
        try:
            x, y = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            x, y = next(iterator)

        # 2. Transfer batch to model device
        x, y = x.to(device), y.to(device)

        # 3. Optimization
        optimizer.zero_grad(set_to_none=True)

        _, loss = model(x, y) # returns a standard torch.Tensor object (specifically, a 0-dimensional scalar tensor).

        loss.backward()


        # Periodic gradient norm tracking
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

            history["grad_norm"].append(grad_norm)
            history["grad_steps"].append(step)



        optimizer.step()

        # 4. Record training loss
        train_loss = float(loss.detach().cpu()) # Returns a new tensor with the exact same value, but disconnected from PyTorch's computation graph (autograd).
        # .cpu(): Copies the tensor from GPU memory (e.g., cuda:0) to system RAM (CPU) and returns a CPU tensor.
        history["train_loss"].append(train_loss)

        # 5. Count processed training tokens
        batch_tokens = y.numel()
        tokens_seen += batch_tokens

        history["train_tokens_seen"].append(tokens_seen)

        # 6. Print training progress
        if step == 1 or step % log_every == 0 or step == num_steps:
            print(
                f"Step {step:>4}/{num_steps}: "
                f"loss={train_loss:.4f}, "
                f"tokens_seen={tokens_seen:,}"
            )

        # 7. Periodic evaluation
        if (
            val_loader is not None
            and eval_every is not None
            and (step % eval_every == 0 or step == num_steps)
        ):

            # Validation dataset
            val_loss = evaluate(
                model,
                val_loader,
                max_batches=max_val_batches
            )

            history["val_loss"].append(val_loss)
            history["val_perplexity"].append(math.exp(val_loss))
            history["val_steps"].append(step)
            history["val_tokens_seen"].append(tokens_seen)

            # Fixed subset of training dataset
            if subset_train_loader is not None:
                eval_train_loss = evaluate(
                    model,
                    subset_train_loader
                )

                history["eval_train_loss"].append(eval_train_loss)

            print(
                f"Validation at step {step}: "
                f"val_loss={val_loss:.4f}"
            )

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

    return (
        total_loss / total_tokens
        if total_tokens > 0
        else float("nan")
    )
