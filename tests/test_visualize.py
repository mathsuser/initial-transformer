
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for automated tests

import matplotlib.pyplot as plt
import pytest

from initial_transformer.visualize import plot_training_history


def assert_line_data(line, expected_x, expected_y):
    """Compare the actual plotted coordinates with expected values."""
    assert list(line.get_xdata()) == expected_x
    assert list(line.get_ydata()) == pytest.approx(expected_y)


def test_full_training_history_visualization():
    history = {
        "train_loss": [3.0, 2.5, 2.0, 1.8],
        "val_steps": [2, 4],
        "val_loss": [2.7, 2.1],
        "eval_train_loss": [2.4, 1.8],
        "grad_steps": [2, 4],
        "grad_norm": [1.4, 0.7],
    }

    fig = plot_training_history(history)

    try:
        axes = fig.axes

        # Four plots: training, evaluation, gap, gradient norm
        assert len(axes) == 4

        # Training loss must use successive optimisation steps
        assert_line_data(
            axes[0].lines[0],
            [1, 2, 3, 4],
            [3.0, 2.5, 2.0, 1.8],
        )

        # Validation and training-evaluation losses
        # must use the recorded evaluation steps
        assert len(axes[1].lines) == 2

        assert_line_data(
            axes[1].lines[0],
            [2, 4],
            [2.7, 2.1],
        )

        assert_line_data(
            axes[1].lines[1],
            [2, 4],
            [2.4, 1.8],
        )

        # Generalisation gap = validation loss - train-eval loss
        assert_line_data(
            axes[2].lines[0],
            [2, 4],
            [0.3, 0.3],
        )

        # Gradient norm must use its own recorded steps
        assert_line_data(
            axes[3].lines[0],
            [2, 4],
            [1.4, 0.7],
        )

        # Every subplot uses optimisation steps on the x-axis
        assert all(
            ax.get_xlabel() == "Optimisation step"
            for ax in axes
        )

    finally:
        plt.close(fig)


def test_optional_metrics():
    # Only training loss is provided
    history = {
        "train_loss": [2.5, 2.0, 1.5],
    }

    fig = plot_training_history(history)

    try:
        # No unnecessary subplots should be created
        assert len(fig.axes) == 1

        assert_line_data(
            fig.axes[0].lines[0],
            [1, 2, 3],
            [2.5, 2.0, 1.5],
        )

    finally:
        plt.close(fig)


def test_block_wise_gradients_share_one_subplot():
    history = {
        "train_loss": [3.0, 2.5],
        "val_steps": [1, 2],
        "val_loss": [2.8, 2.4],
        "eval_train_loss": [2.9, 2.5],
        "grad_steps": [1, 2],
        "grad_norm": [0.8, 0.6],
        "block-wise-gradients": [
            {
                "self_attention": {"scaled_gradient": 0.4},
                "feed_forward": {"scaled_gradient": 0.2},
            },
            {
                "self_attention": {"scaled_gradient": 0.3},
                "feed_forward": {"scaled_gradient": 0.1},
            },
        ],
    }

    fig = plot_training_history(history)

    try:
        assert len(fig.axes) == 5
        block_ax = fig.axes[4]
        assert len(block_ax.lines) == 2
        assert [line.get_label() for line in block_ax.lines] == [
            "self_attention",
            "feed_forward",
        ]
        assert_line_data(block_ax.lines[0], [1, 2], [0.4, 0.3])
        assert_line_data(block_ax.lines[1], [1, 2], [0.2, 0.1])
    finally:
        plt.close(fig)


@pytest.mark.parametrize("include_block_gradients", [False, True])
def test_clipped_gradient_norm_uses_its_own_subplot(include_block_gradients):
    history = {
        "train_loss": [3.0, 2.5],
        "grad_steps": [1, 2],
        "grad_norm": [2.0, 1.5],
        "grad_norm-post-clipping": [1.0, 0.9],
    }
    if include_block_gradients:
        history["block-wise-gradients"] = [
            {"self_attention": {"scaled_gradient": 0.4}},
            {"self_attention": {"scaled_gradient": 0.3}},
        ]

    fig = plot_training_history(history)

    try:
        expected_axes = 4 if include_block_gradients else 3
        assert len(fig.axes) == expected_axes
        clipped_ax = fig.axes[-1]
        assert clipped_ax.get_ylabel() == "Clipped Gradient norm"
        assert len(clipped_ax.lines) == 1
        assert_line_data(clipped_ax.lines[0], [1, 2], [1.0, 0.9])
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "history, error_message",
    [
        (
            {"train_loss": []},
            "Training loss history is empty",
        ),
        (
            {
                "train_loss": [2.0],
                "val_steps": [1],
                "val_loss": [],
            },
            "Validation steps and losses must have equal lengths",
        ),
        (
            {
                "train_loss": [2.0],
                "val_steps": [1],
                "val_loss": [1.8],
                "eval_train_loss": [1.7, 1.6],
            },
            "Training-evaluation losses are not aligned",
        ),
        (
            {
                "train_loss": [2.0],
                "grad_steps": [1],
                "grad_norm": [],
            },
            "Gradient steps and norms must have equal lengths",
        ),
    ],
)
def test_invalid_training_history(history, error_message):
    with pytest.raises(ValueError, match=error_message):
        plot_training_history(history)
