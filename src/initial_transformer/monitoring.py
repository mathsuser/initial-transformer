import torch
import psutil
import os




def synchronize_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elif device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cpu":
        pass

    else:
        raise ValueError(f"Unsupported device: {device}")


def cpu_memory_snapshot(process: psutil.Process | None = None) -> float:
    if process is None:
        process = psutil.Process(os.getpid())
    elif not isinstance(process, psutil.Process):
        raise TypeError(
            f"Expected psutil.Process or None, got {type(process).__name__}"
        )

    return process.memory_info().rss / (1024**2)


def reset_accelerator_peak_memory(device: torch.device) -> None:
    """Reset CUDA peak memory counters before training."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def accelerator_memory_snapshot(device: torch.device) -> dict[str, float]:
    """Return accelerator memory statistics in MiB."""

    mib = 1024 ** 2

    if device.type == "cuda":
        return {
            "cuda_peak_allocated_mib":
                torch.cuda.max_memory_allocated(device) / mib,
            "cuda_peak_reserved_mib":
                torch.cuda.max_memory_reserved(device) / mib,
        }

    elif device.type == "mps":
        return {
            "mps_current_tensor_mib":
                torch.mps.current_allocated_memory() / mib,
            "mps_current_driver_mib":
                torch.mps.driver_allocated_memory() / mib,
        }

    elif device.type == "cpu":
        return {}

    else:
        raise ValueError(f"Unsupported device: {device}")


def parameter_breakdown(model):
    if not isinstance(model, torch.nn.Module):
        raise TypeError("Expected a torch.nn.Module instance.")

    return {
        name: param.numel()
        for name, param in model.named_parameters()
    }
    