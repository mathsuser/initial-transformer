import torch
import psutil
import os
import math 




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

    breakdown = {
        "token_embeddings": 0,
        "positional_encoding": 0,
        "self_attention": 0,
        "feed_forward": 0,
        "layer_norm": 0,
        "output_head": 0,
    }

    for name, param in model.named_parameters():

        if name.startswith("tokens."):
            component = "token_embeddings"

        elif name.startswith("positions."):
            component = "positional_encoding"

        elif ".self_attn." in name:
            component = "self_attention"

        elif ".ffn." in name:
            component = "feed_forward"

        elif (
            ".ln1." in name
            or ".ln2." in name
            or name.startswith("final_norm.")
        ):
            component = "layer_norm"

        elif name.startswith("lm_head."):
            component = "output_head"

        else:
            raise ValueError(f"Unclassified parameter: {name}")

        breakdown[component] += param.numel()

    if sum(breakdown.values()) != sum(
        p.numel() for p in model.parameters()
    ):
        raise ValueError("Parameter counts do not reconcile.")

    return breakdown


def calculate_block_gradients(parameter_groups):


    blocks = {name: {"n_params": 0, "total_gradient": 0, "scaled_gradient": None}
              for name in parameter_groups.keys()}

    
    
    for comp, params_list in parameter_groups.items():
        n_params = 0
        squared_norm = 0
        for p in params_list:
            
            if p.grad is not None: 
                n_params += p.numel()
                squared_norm += p.grad.detach().norm(2)**2

        if n_params == 0:
            del blocks[comp]

        else: 
            total_grad = squared_norm.sqrt().item()
            blocks[comp]["total_gradient"] = total_grad
            blocks[comp]["scaled_gradient"] = total_grad/ math.sqrt(n_params)
            blocks[comp]["n_params"] = n_params
    
    
    return blocks        

def make_parameter_groups(model):
    if not isinstance(model, torch.nn.Module):
        raise TypeError("Expected a torch.nn.Module instance.")

    component_names = {
    "token_embeddings": [],
    "positional_encoding": [],
    "self_attention": [],
    "feed_forward": [],
    "layer_norm": [],
    "output_head": []
}


    for name, param in model.named_parameters():

        if name.startswith("tokens."):
            component = "token_embeddings"
            component_names[component].append(param)

        elif name.startswith("positions."):
            component = "positional_encoding"
            component_names[component].append(param)

        elif ".self_attn." in name:
            component = "self_attention"
            component_names[component].append(param)

        elif ".ffn." in name:
            component = "feed_forward"
            component_names[component].append(param)

        elif (
            ".ln1." in name
            or ".ln2." in name
            or name.startswith("final_norm.")
        ):
            component = "layer_norm"
            component_names[component].append(param)

        elif name.startswith("lm_head."):
            component = "output_head"
            component_names[component].append(param)

        else:
            raise ValueError(f"Unclassified parameter: {name}")

    return component_names   


def calculate_block_updates(parameter_groups_before, parameter_groups_after):

    # raise value error if boths dicts do not match

    if parameter_groups_before.keys() != parameter_groups_after.keys():
        raise ValueError("The dictionaries keys are not equal.")



    blocks = {name: {"relative_update_norm": None, "absolute_update_norm": 0}
              for name in parameter_groups_before.keys()}

    
    
    for comp, _ in parameter_groups_before.items():
        
        abs_update_norm = 0
        squared_norm_before = 0
        n_params = 0
        if len(parameter_groups_before[comp]) != len(parameter_groups_after[comp]):
            raise ValueError(f"Parameter lists for {comp} have different lengths.")
        for param_before, param_after in zip(parameter_groups_before[comp],parameter_groups_after[comp]):    
            
            if param_before.shape != param_after.shape:
                raise ValueError(f"Parameters in {comp} have different shapes.")
            if param_after.grad is not None:
                n_params += param_after.numel()
                abs_update_norm +=  (param_after - param_before).detach().norm(2)**2
                squared_norm_before += param_before.detach().norm(2)**2
            
        if n_params == 0:
                    del blocks[comp]
        
        else: 
            blocks[comp]["absolute_update_norm"] = abs_update_norm.sqrt().item()
            norm_before = squared_norm_before.sqrt().item()        
            if norm_before != 0:
            
                blocks[comp]["relative_update_norm"] = blocks[comp]["absolute_update_norm"] / norm_before
        
    return blocks   



def estimate_transformer_flops(model, batch_size: int, seq_len: int) -> dict:
    """Estimate matrix-multiplication FLOPs for the current Transformer."""

    if not isinstance(model, torch.nn.Module):
        raise TypeError("Expected a torch.nn.Module instance.")

    if not hasattr(model, "config"):
        raise TypeError("Expected a model with a config attribute.")

    if batch_size <= 0 or not 0 < seq_len <= model.config.max_seq_len:
        raise ValueError("Invalid batch size or sequence length.")

    config = model.config

    B = batch_size
    T = seq_len
    D = config.d_model
    F = config.d_ff
    V = config.vocab_size
    L = config.n_layers

    # Q, K, V projections and attention output projection
    projections = L * 8 * B * T * D**2

    # Attention scores (QK^T) and weighted values (AV)
    attention_products = L * 4 * B * T**2 * D

    self_attention = projections + attention_products

    # Two linear layers per feed-forward network
    feed_forward = L * 4 * B * T * D * F

    # Final hidden-state projection to vocabulary logits
    output_head = 2 * B * T * D * V

    forward_total = self_attention + feed_forward + output_head

    # Approximation: backward matmul work ~= 2 x forward matmul work
    training_step_estimate = 3 * forward_total

    return {
        "self_attention": self_attention,
        "feed_forward": feed_forward,
        "output_head": output_head,
        "forward_total": forward_total,
        "training_step_estimate": training_step_estimate,
    }



def estimated_flops_per_second(
    total_training_flops: int,
    train_seconds: float
) -> float:

    if total_training_flops < 0:
        raise ValueError("FLOPs cannot be negative.")

    if train_seconds <= 0:
        raise ValueError("Training time must be positive.")

    return total_training_flops / train_seconds
