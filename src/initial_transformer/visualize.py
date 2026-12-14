import matplotlib.pyplot as plt
from pathlib import Path


def plot_training_history(history):

    train_loss = history.get("train_loss", [])
    val_steps = history.get("val_steps", [])
    val_loss = history.get("val_loss", [])
    grad_steps = history.get("grad_steps",[])
    grad_norm = history.get("grad_norm", [])
    block_wise_grad = history.get("block-wise-gradients", [])
    eval_train_loss = history.get("eval_train_loss", [])
    grad_norm_clipped = history.get("grad_norm-post-clipping", [])
            
        

    # Validate required training history
    if not train_loss:
        raise ValueError("Training loss history is empty.")

    # Validate evaluation-history alignment
    if len(val_steps) != len(val_loss):
        raise ValueError("Validation steps and losses must have equal lengths.")

    if eval_train_loss and len(eval_train_loss) != len(val_steps):
        raise ValueError("Training-evaluation losses are not aligned with validation steps.")

    if len(grad_steps) != len(grad_norm):
        raise ValueError("Gradient steps and norms must have equal lengths.")

    if grad_norm_clipped and len(grad_steps) != len(grad_norm_clipped):
        raise ValueError("Gradient steps and clipped gradient norms must have equal lengths.")

    if block_wise_grad and len(grad_steps) != len(block_wise_grad):
        raise ValueError("Gradient steps and block-wise gradients must have equal lengths.")

    # Determine how many plots are available
    has_gap = bool(val_loss and eval_train_loss)
    n_plots = (
        1
        + bool(val_loss)
        + has_gap
        + bool(grad_norm)
        + bool(block_wise_grad)
        + bool(grad_norm_clipped)
    )

    fig, axes = plt.subplots(
        n_plots, 1,
        figsize=(8, 3 * n_plots),
        squeeze=False,
        constrained_layout=True
    )

    axes = axes.flatten()

    # Plot 1: Training-step loss
    steps = range(1, len(train_loss) + 1)

    axes[0].plot(steps, train_loss, label="Training-step loss")
    axes[0].set_ylabel("Cross-entropy")
    axes[0].legend()

    plot_idx = 1

    # Plot 2: Evaluation losses
    if val_loss:
        ax = axes[plot_idx]
        plot_idx += 1

        ax.plot(val_steps, val_loss, label="Validation loss")

        if eval_train_loss:
            ax.plot(
                val_steps,
                eval_train_loss,
                label="Training-evaluation loss"
            )

        ax.set_ylabel("Cross-entropy")
        ax.legend()

    # Plot 3: Generalisation gap
    if has_gap:
        gap = [
            v - t for v, t in zip(val_loss, eval_train_loss)
        ]

        ax = axes[plot_idx]
        plot_idx += 1
        ax.plot(val_steps, gap, label="Generalisation gap")
        ax.axhline(0, linestyle="--", color="gray")
        ax.set_ylabel("Loss difference")
        ax.legend()

    if grad_norm:
        ax = axes[plot_idx]
        plot_idx += 1
        ax.plot(grad_steps, grad_norm, label="Gradient norm")
        ax.set_ylabel("Gradient norm")
        ax.legend()

    if block_wise_grad:
        ax = axes[plot_idx]
        plot_idx += 1
        block_names = dict.fromkeys(
            name for step_values in block_wise_grad for name in step_values
        )
        for name in block_names:
            values = [
                step_values.get(name, {}).get("scaled_gradient", float("nan"))
                for step_values in block_wise_grad
            ]
            ax.plot(grad_steps, values, label=name)

        ax.set_ylabel("Scaled gradient norm")
        ax.legend(title="Block")

    if grad_norm_clipped:
        ax = axes[plot_idx]
        ax.plot(grad_steps, grad_norm_clipped, label="Clipped Gradient norm")
        ax.set_ylabel("Clipped Gradient norm")
        ax.legend()



    # Common formatting
    for ax in axes:

        ax.set_xlabel("Optimisation step")
        ax.grid(True)

    return fig


def save_training_history(history, save_path: str | Path) -> None:
    fig = plot_training_history(history)
    try:
        fig.savefig(save_path)
    finally:
        plt.close(fig)


def plot_scheduler_history(history):
    learning_rates = history.get("lr_scheduler")
    if not learning_rates:
        return None

    steps = range(1, len(learning_rates) + 1)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8), layout="constrained")
    axes[0].plot(steps, learning_rates)
    axes[0].set_ylabel("Learning rate")
    axes[1].plot(steps, history["train_loss"])
    axes[1].set_ylabel("Training loss")
    axes[2].scatter(history["val_steps"], history["val_loss"])
    axes[2].set_ylabel("Validation loss")
    axes[2].set_xlabel("Optimiser step")

    for ax in axes:
        ax.grid(True)

    return fig


def save_scheduler_history(history, save_path: str | Path) -> None:
    fig = plot_scheduler_history(history)
    if fig is None:
        return
    try:
        fig.savefig(save_path)
    finally:
        plt.close(fig)
