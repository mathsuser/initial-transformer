import torch

def synchronize_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elif device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cpu":
        pass

    else:
        raise ValueError(f"Unsupported device: {device}")