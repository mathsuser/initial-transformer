
"""
The current script uses the pre trained Decoder Only transformer on sample.txt  dataset to make inference.
The script aims at illustrating the generation step only. 
"""
from initial_transformer.tokenizer import tokenize_text, decode_tokens, tokenizer
from initial_transformer.inference import generate
from initial_transformer.config import (
    ModelConfig,
    RuntimeConfig,
    InferenceConfig,
)
from initial_transformer.model import DecoderOnlyTransformer
from pathlib import Path
import torch



# 0. Resolve project root from the script location
project_root = Path(__file__).resolve().parent.parent

# Construct and resolve the checkpoint path
path = (project_root / "checkpoints" / "tiny_decoder.pt").resolve()

# Verify existence before loading
if not path.is_file():
    raise FileNotFoundError(f"Checkpoint not found: {path}")

# 1. Load the model - Raise Error if loading fails


runtime_config = RuntimeConfig(device="auto")
device = runtime_config.device


try:
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    restored_config = ModelConfig(**checkpoint["model_config"])
    restored_model = DecoderOnlyTransformer(restored_config)
    restored_model.load_state_dict(checkpoint["model_state"])
    restored_model = restored_model.to(device) 
    restored_model.eval() # Switch to eval mode to deactivate the dropout used inside the architecture 

except Exception as exc:
    raise RuntimeError(
        "Failed to load or reconstruct the model from the checkpoint."
    ) from exc

# 2. Inference

# 2.a Setup the Inference workflow

inference_config = InferenceConfig(
    max_new_tokens=100,
    temperature=0.5,
    top_k=50,
    eos_id=None,
    greedy=False,
    seed=42,
)

torch.manual_seed(inference_config.seed)

# 2.b Choose a test prompt

test_prompt = "The "


# 2.c Convert prompt into tokens using the tokeniser

prompt_ids = tokenize_text(test_prompt)["input_ids"]
if not prompt_ids:
    prompt_ids = [tokenizer.bos_token_id]
ids = torch.tensor([prompt_ids], dtype=torch.long)

# 2.d  Move input to the same device as the model

ids = ids.to(device) # place the prompt on the model's selected device.

# 2.d Inference using temperature sampling
output = generate(
    restored_model,
    ids,
    max_new_tokens=inference_config.max_new_tokens,
    temperature=inference_config.temperature,
    top_k=inference_config.top_k,
    eos_id=inference_config.eos_id,
    greedy=inference_config.greedy
)

print("sample:", repr(decode_tokens(output[0].tolist())))