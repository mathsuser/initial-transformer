
"""
The current script uses a pretrained Decoder Only transformer and runs an inference workflow using a chosen sampling method. 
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
import time
import uuid
from dataclasses import asdict
import json


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUN_DIR = PROJECT_ROOT / "runs"
PROMPTS_COLLECTION = [
    'The ',
    'First Citizen:',
    'To be',
    'My lord',
    'I do not', 
    'The king is', 
    'Thou art',
    'Finance is'
]


def _create_inference_dir(base_dir: str = "inference") -> Path:

    base_path = PROJECT_ROOT / base_dir
    base_path.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:6]
    run_id = f"{ts}_{uid}"
    
    run_dir = base_path / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _load_model(path_to_file: Path, device):
    if not path_to_file.is_file():
    
           
            raise FileNotFoundError(f"Path {path_to_file} to model weights  not found.")

    try:
        checkpoint = torch.load(
            path_to_file,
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


    return restored_model

def _validate_prompts(prompt_collection : list[str] = PROMPTS_COLLECTION) -> None:

    for prompt in prompt_collection: 
        if not isinstance(prompt, str):
            raise TypeError(f"{prompt} must be a string, got {type(prompt).__name__}.")

def _get_model_path(run_repo: Path = DEFAULT_RUN_DIR, run_ID: str| None = None) -> Path: 
     """
     Resolves the model path for two behaviours: 
        - Explicit selection: The user provides a run ID when investigating a particular experiment.
        - Default selection: Retreives the latest run containing a checkpoint when no run ID is specified. 
        
     """

     if not run_repo.is_dir(): 
        raise FileNotFoundError(f"{run_repo} is not found.")
     if not any(run_repo.iterdir()):
         raise FileNotFoundError(f"{run_repo} is empty.")
    # Explicit selection
     if run_ID is not None:
        model_path_ID = run_repo / run_ID
        if not model_path_ID.is_dir(): 
                raise FileNotFoundError(f"{model_path_ID} is not found.")
        else: 
             return model_path_ID / "trained_decoder.pt"
    # Automatic selection
     else: 
        available_runs = []
        for path in run_repo.iterdir():
            decoder_path = path / "trained_decoder.pt"
            if decoder_path.is_file():
                available_runs.append(decoder_path)
        if len(available_runs)==0:
            raise FileNotFoundError(f"No checkpoints found in the {run_repo}.")      
        available_runs.sort()
        return available_runs[-1]
            
def _save_inference_config(model_file: Path, device, inference_config: InferenceConfig, inference_repo: Path) -> None:
    
    inference_cfg ={
        "model_file": str(model_file),
        "Device": str(device),
        "inference_config": asdict(inference_config),
    }
    inference_cfg_path = inference_repo / "persistence.json"
    with inference_cfg_path.open("w", encoding="utf-8") as file:
        json.dump(inference_cfg, file, ensure_ascii=False, indent=2)
        file.write("\n")

    print(f"Inference artifact persistence saved to {inference_cfg_path}")


# ==========================================
# 2. Main Execution Pipeline
# ==========================================

def main() -> None: 

    # 1. Load model 
    model_file = _get_model_path()

    # 2. Create inference repo
    inference_dir = _create_inference_dir()

    runtime_config = RuntimeConfig(device="auto")
    device = runtime_config.device

    restored_model = _load_model(path_to_file=model_file, device= device)
    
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

    
    generated_samples = []


    _validate_prompts()



    for index, prompt in enumerate(PROMPTS_COLLECTION):
        test_prompt = prompt
        # 2.c Convert prompt into tokens using the tokeniser

        prompt_ids = tokenize_text(test_prompt)["input_ids"]
        if not prompt_ids:
            prompt_ids = [tokenizer.bos_token_id]
        ids = torch.tensor([prompt_ids], dtype=torch.long)

        # 2.d  Move input to the same device as the model

        ids = ids.to(device) # place the prompt on the model's selected device.

        # 2.e Inference using temperature sampling
        output = generate(
            restored_model,
            ids,
            max_new_tokens=inference_config.max_new_tokens,
            temperature=inference_config.temperature,
            top_k=inference_config.top_k,
            eos_id=inference_config.eos_id,
            greedy=inference_config.greedy
        )
        text = decode_tokens(output[0].tolist())
        generated_samples.append({"prompt": prompt,
                                 "text": text})



    generated_answers_path = inference_dir / "generated_answers.json"
    with generated_answers_path.open("w", encoding="utf-8") as file:
        json.dump(generated_samples, file, ensure_ascii=False, indent=2)
    print(f"Generated answers for provided collection saved to {generated_answers_path}. ")
    # 3. Save inference cfg:
    _save_inference_config(model_file=model_file, 
                           device=device,
                           inference_config=inference_config,
                           inference_repo=inference_dir)
    

     

# ==========================================
# 3. Entry Point Guard
# ==========================================

if __name__ == "__main__":
    main()
    # One-off manual check
    #path = _get_model_path()
    #print(path)
    #raise SystemExit(0)    