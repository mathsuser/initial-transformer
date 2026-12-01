"""
Data handling module for reading and splitting a text corpus. This module provides functions to read a text corpus from a specified file path and split it into training and validation sets based on a given fraction. 
The module is subject to change when the corpus becomes more complex.
There is no test_data.py file for this module, as the functions are straightforward and do not require extensive testing. 

"""

from pathlib import Path
from torch.utils.data import Dataset, Subset
import torch


def read_corpus(path):
    """"
    Reads the text corpus from the specified file path. Uses UTF-8 encoding to handle a wide range of characters, including emojis and special symbols.
    Args:
        path (str): The file path to the text corpus.
    Returns:
        str: The content of the text corpus as a string.
    """
    return Path(path).read_text(encoding="utf-8")


def split_corpus(corpus, train_fraction=0.9):
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0,1)")
    cut = int(len(corpus) * train_fraction)
    return corpus[:cut], corpus[cut:]



# Build the pairs (input_ids, target_ids) for training and validation : the training examples


class NextTokenDataset(Dataset):
    """Non-padded sliding windows, labels shifted right by one token."""
    def __init__(self, token_ids, context_length, stride=1):
        self.ids = torch.as_tensor(token_ids, dtype=torch.long)
        self.context_length = context_length
        self.starts = list(range(0, len(self.ids) - context_length, stride))
        if not self.starts:
            raise ValueError("Corpus must contain at least context_length+1 tokens")

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        s = self.starts[index]
        return self.ids[s:s+self.context_length], self.ids[s+1:s+self.context_length+1]


def build_random_subset(subset_size: int, seed: int, train_dataset: Dataset) -> Subset:
    """Build a reproducible random subset of the training dataset."""
    if subset_size <= 0:
        raise ValueError("subset_size must be positive")

    generator = torch.Generator().manual_seed(seed)

    n_eval = min(subset_size, len(train_dataset))

    indices = torch.randperm(
            len(train_dataset),
            generator=generator
    )[:n_eval].tolist()
    
    subset_train = Subset(train_dataset, indices) 

    return subset_train   







