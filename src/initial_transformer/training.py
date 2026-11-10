
import torch


def train_steps(
    model,
    loader,
    optimizer,
    num_steps,
    val_loader=None,
    log_every=10,
    eval_every=50,
    max_val_batches=None
):
    # Detect the device on which the model resides
    device = next(model.parameters()).device

    model.train()

    history = {
        "train_loss": [],
        "train_tokens_seen": [],
        "val_loss": [],
        "val_steps": [],
        "val_tokens_seen": []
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

        _, loss = model(x, y)

        loss.backward()
        optimizer.step()

        # 4. Record training loss
        train_loss = float(loss.detach().cpu())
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

        # 7. Periodic validation
        if (
            val_loader is not None
            and eval_every is not None
            and (step % eval_every == 0 or step == num_steps)
        ):

            val_loss = evaluate(
                model,
                val_loader,
                max_batches=max_val_batches
            )

            history["val_loss"].append(val_loss)
            history["val_steps"].append(step)
            history["val_tokens_seen"].append(tokens_seen)

            print(
                f"Validation at step {step}: "
                f"loss={val_loss:.4f}"
            )

    return history


@torch.no_grad()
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

            # Non-padded: all target positions are valid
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
