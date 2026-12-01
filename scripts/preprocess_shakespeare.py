"""
This script prepares the training, validation and testing token ids from the tiny Shakespeare dataset.
The scripts executes the following workflow: 
1. loads and reads the corpus from the dataset, 
2. performs exploratory data analysis (EDA) of the corpus,
3. splits the dataset into training, validation, and test sets using a contiguous splitting method, 
4. tokenizes the raining, validation, and test text data, and 
5. saves the three sets of text data with the corresponding token ids for downstream training workflow. 
"""

from pathlib import Path
from collections import Counter
from collections.abc import Sequence
import random
from typing import Literal
import json
import torch
from initial_transformer.tokenizer import tokenize_text
import pandas as pd
from initial_transformer.config import DataConfig


# Resolve project root and corpus path from the script location


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS_PATH = PROJECT_ROOT / "corpus" / "raw" / "tiny_shakespeare.txt"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "processing" / "tiny-shakespeare"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "tiny-shakespeare"


DATA_CONFIG =  DataConfig(
    train_fraction=0.8
    )


# ==========================================
# 1. Helper functions
# ==========================================  

def _read_corpus(path: str | Path) -> str:
    """"
    Reads the text corpus from the specified file path. Uses UTF-8 encoding to handle a wide range of characters, including emojis and special symbols.
    Args:
        path (str): The file path to the text corpus.
    Returns:
        str: The content of the text corpus as a string.
    """
    return Path(path).read_text(encoding="utf-8")

def _number_of_empty_lines(corpus: str) -> int:
    """
    Counts the number of empty lines in the given text corpus.
    Args:
        corpus (str): The text corpus to analyze.
    Returns:
        int: The number of empty lines in the corpus.
    """

    lines = corpus.splitlines()
    n = 0
    for line in lines:
        if not line.strip():
            n+=1
    return n        

def _get_lines_record(corpus: str) -> dict[int, dict[str, bool | str]]:
    """
    Creates a record of lines in the given text corpus, indicating whether each line is empty and storing the line's text.
    Args:
        corpus (str): The text corpus to analyze.
    Returns:
        dict[int, dict[str, bool | str]]: A dictionary where each key is a line index and the value is another dictionary containing:
            - "is_empty" (bool): True if the line is empty, False otherwise.
            - "text" (str): The text of the line, with trailing newline characters removed.
    """

    lines = corpus.splitlines()
    lines_record = {}
    for i, line in enumerate(lines):
        lines_record[i] = {"is_empty": not line.strip(),
                           "text": line.rstrip("\n"), }

    return lines_record    

def _plot_histogram_characters(
    char_counts: Sequence[tuple[str, int]],
    title: str = "Top 20 Characters",
    output_path: str | Path | None = None,
    show: bool = False,
) -> None:
        
    if not char_counts:
            print("No data to plot.")
            return
    
    chars, freqs = zip(*char_counts)
    labels = [repr(c) if c.isspace() else c for c in chars]

    
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, freqs, color="skyblue", edgecolor="black")
    ax.set_xlabel("Characters")
    ax.set_ylabel("Frequency")
    ax.set_title(title)

    # Save artifact BEFORE calling plt.show()
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    # Free memory so multiple calls don't overlap or leak RAM
    plt.close(fig)


def _get_line_info(line_index: int, lines_record: dict[int, dict[str, bool | str]]) -> dict:
    """
    Returns the text and whether the line is empty or not for a given line index within the lines record. 
    """

    if line_index not in lines_record:
        raise ValueError(f"Line index {line_index} was not found in lines_record.")
    info = {}

    for index in range(line_index - 2, line_index + 3):
        if index in lines_record:
            info[index] = lines_record[index]["text"]    

    return info


def _contiguous_splitting(corpus: str, train_fraction: float = 0.8, splitting_method: Literal["character-level", "line-level"] = "character-level"): 

    """
    takes a preprocessed corpus and a training fraction between 0 nd 1, 
    returns train data set as train_fraction of the corpus, 
    validation set and testing set as (1- train_fraction)/ 2 fraction of the corpus.
    
    The method supports both character-level contiguous splitting, and  line-level splitting

    In the former, the train dataset is built using train_fraction of the characters of the corpus.
    In the latter, the train dataset is built using train_fraction of the lines of the corpus.

    """
    if train_fraction > 1 or train_fraction < 0:
        raise ValueError(f"{train_fraction} must be between 0 and 1.")

    test_fraction = (1 - train_fraction)/2  # also validation fraction

    if splitting_method == "character-level": 

        cut_train = int(len(corpus) * train_fraction)
        cut_test =  int(len(corpus) * test_fraction) # also cut_validation 

        train_set = corpus[:cut_train]
        validation_set =  corpus[cut_train:cut_train+cut_test]
        test_set = corpus[cut_train+cut_test:]

    else: 

        # get the lines 
        corpus_lines = corpus.splitlines(keepends=True)
       
        # Slice the list of lines
        cut_train = int(len(corpus_lines) * train_fraction)
        cut_test =  int(len(corpus_lines) * test_fraction) # also cut_validation 
        train_lines = corpus_lines[:cut_train]
        validation_lines =  corpus_lines[cut_train:cut_train+cut_test]
        test_lines = corpus_lines[cut_train+cut_test:] 

        train_set = "".join(train_lines)
        validation_set = "".join(validation_lines)
        test_set = "".join(test_lines)

    return train_set, validation_set, test_set




# ==========================================
# 2. Main Execution Pipeline
# ==========================================

def main() -> None:
    # Within main() so importing the script does not create directories. 
    DEFAULT_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Read Corpus
    
    if not DEFAULT_CORPUS_PATH.is_file():

        # Check if the file exists.
        raise FileNotFoundError(f"Corpus path  for Tiny Shakespeare not found: {DEFAULT_CORPUS_PATH}")

    else: 
        # Read the corpus for EDA: 
        corpus = _read_corpus(DEFAULT_CORPUS_PATH)


    # 2. Exploratory Data Analysis (EDA)
    corpus_lines = corpus.splitlines()
    print("--- Summary of the EDA (Tiny Shakespeare dataset) ---\n")
    print(f"Corpus path: {DEFAULT_CORPUS_PATH}")
    print(f"Number of corpus characters: {len(corpus)}")
    print(f"Number of corpus lines: {len(corpus_lines)}")
    print(f"Number of corpus words: {len(corpus.split())}")
    print(f"Number of unique characters: {len(set(corpus))}")
    print(f"Number of unique words: {len(set(corpus.split()))}")
    print(f"Number of empty lines: {_number_of_empty_lines(corpus)}\n")

    top_20_characters = Counter(corpus).most_common(20)

    char_distribution_path = DEFAULT_ARTIFACT_DIR / "char_distribution.png"
    _plot_histogram_characters(char_counts = top_20_characters, output_path=char_distribution_path)
    print(f"Histogram of top 20 characters saved to {char_distribution_path}")



    # 3. Structural analysis of empty lines

    lines_record = _get_lines_record(corpus=corpus)
    empty_lines_indices = [idx for idx, info in lines_record.items() if info.get("is_empty")]

    n_to_select = min(50, len(empty_lines_indices))
    seed = 42
    selected = random.Random(seed).sample(empty_lines_indices, n_to_select)

    empty_lines_info = {index: _get_line_info(index, lines_record) for index in selected}
    empty_lines_path = DEFAULT_ARTIFACT_DIR / f"{n_to_select}_selected_empty_lines_{seed}.json"
    
    with empty_lines_path.open("w", encoding="utf-8") as file:
        json.dump({"empty_lines": empty_lines_info}, file, ensure_ascii=False, indent=2)

    # 4. Split the corpus into train, validate and test. 

    train_set, validation_set, test_set = _contiguous_splitting(corpus=corpus, train_fraction=DATA_CONFIG.train_fraction, splitting_method= "line-level")


    # 5. tokenize the train, validation and test sets using BPT GPT-2 tokeniser

    train_tokenized = tokenize_text(train_set)
    validation_tokenized = tokenize_text(validation_set)
    test_tokenized = tokenize_text(test_set)

    train_ids = train_tokenized["input_ids"]
    validation_ids = validation_tokenized["input_ids"]
    test_ids = test_tokenized["input_ids"]


    splits = {
        "Training": (train_set, train_ids),
        "Validation": (validation_set, validation_ids),
        "Test": (test_set, test_ids),
    }


    summary_tokens = {
        name: {
            "Number of characters": len(text),
            "Number of tokens": len(ids),
            "Number of distinct token IDs": len(set(ids)),
            "Characters per token": len(text) / len(ids) if ids else None,
            "Minimum token ID": min(ids) if ids else None,
            "Maximum token ID": max(ids) if ids else None,
        }
        for name, (text, ids) in splits.items()
    }


    summary_df = pd.DataFrame.from_dict(summary_tokens, orient= "index").T

    tokenisation_summary_path = DEFAULT_ARTIFACT_DIR / "tokenisation_summary.csv"
    summary_df.to_csv(tokenisation_summary_path)
    print(summary_df)
    print(f"Tokenisation summary saved to {tokenisation_summary_path}")

    # 6. Save the splitted datasets

    for split_name, tensor_data in splits.items():
            file_name = DEFAULT_DATA_DIR / f"{split_name}.pt"
            torch.save(tensor_data[1], file_name)
            print(f"{split_name} data saved to {file_name}")
    
    metadata =  {
            "dataset_name": "tiny_shakespeare",
            "tokenizer_id": "openai-community/gpt2",
            "tokenizer_revision": None,
            "vocab_size": 50257,
            "splitting_method": "line-level",
            "train_fraction": DATA_CONFIG.train_fraction,
            "source_checksum": {
                "algorithm": "sha256",
                "value": "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
            },
            "splits": {
                "training": { "split": "training", "num_tokens": len(train_ids) },
                "validation": { "split": "validation", "num_tokens": len(validation_ids) },
                "test": { "split": "test", "num_tokens": len(test_ids) }
            }
            }

    metadata_path = DEFAULT_DATA_DIR / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
        file.write("\n")
# ==========================================
# 3. Entry Point Guard
# ==========================================

if __name__ == "__main__":
    main()