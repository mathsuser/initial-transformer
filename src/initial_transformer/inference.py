"""
Autoregressive decoding, with greedy decoding and stochastic sampling, including temperature scaling and optional top-k filtering.

The current implementation supports batching for computational throuput.
Batching is useful for generating responses to multiple prompts or multiple sampled continuations of the same prompt.
 A GPU can process multiple sequences in parallel, often more efficiently than processing them individually.


Here, the Threshold-based top-k sampling is used instead of the index based selection method: 

The threshold-based top-k retains all tokens tied at the kth-highest logit.

Its Advantage is treating equally scored tokens consistently. Its limitation is that more than k tokens may remain eligible.

Index-based selection: torch.topk(logits, k) returns exactly k values and their corresponding token indices
 """
import torch


@torch.no_grad() # Deactivate gradient calculations
def generate(model, input_ids, max_new_tokens=50, temperature=1.0,
             top_k=None, eos_id=None, greedy=False):
    """Token IDs (B,T) -> (B,T+new_tokens); right-side context crop if needed.

    For positional embeddings the cropped context restarts at position zero.
    This is standard small-window demonstration, not a sliding-window KV cache.
    """
    # Conditions to be satisfied first; error otherwise. 
    if input_ids.ndim != 2 or input_ids.shape[1] < 1:
        raise ValueError("input_ids must be nonempty shape (B,T)")
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive")
    was_training = model.training # True if model was in training mode ; False otherwise
    model.eval() # Switch on evaluation mode and disable the Dropout
    out = input_ids.clone()
    finished = torch.zeros(out.shape[0], dtype=torch.bool, device=out.device)
    try:
        for _ in range(max_new_tokens): # Rolling window in terms of which tockens are selected with a maximum length of model.config.max_seq_len
            context = out[:, -model.config.max_seq_len:] # selects the most recent tokens, limited by the model's context window. The implementation uses a rolling context window. 
            logits, _ = model(context) # computes vocabulary logits for every context position.
            next_logits = logits[:, -1, :] / temperature # selects the vocabulary logits at the last position, used to predict the next token. Temperature controls how concentrated the sampling probabilities become.
            if top_k is not None: # 
                k = min(top_k, next_logits.shape[-1])
                kth = torch.topk(next_logits, k, dim=-1).values[:, -1, None]
                next_logits = next_logits.masked_fill(next_logits < kth, float("-inf"))
            if greedy:
                next_token = next_logits.argmax(dim=-1, keepdim=True) # greedy decoding : generic text; selects the most probable word
            else:
                probs = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1) # num_samples specifies how many token IDs torch.multinomial() draws from each probability distribution.

            if eos_id is not None:
                eos_tokens = torch.full_like(next_token, eos_id)
                next_token = torch.where(finished[:, None], eos_tokens, next_token)
                finished |= next_token.squeeze(1).eq(eos_id)

            out = torch.cat((out, next_token), dim=1)
            if eos_id is not None and bool(finished.all()):
                break
        return out
    finally:
        model.train(was_training) # This line restores the model's original training/evaluation mode after generation finishes.
