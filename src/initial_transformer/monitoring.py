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
    