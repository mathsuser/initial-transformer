# From root directory, run the following command to execute the test:
# python -m pytest tests/test_data.py -v

from initial_transformer.data import *
import torch


def test_shifted_dataset():
    context_length = 2
    token_ids = torch.arange(0, 10,1)
    test_dataset = NextTokenDataset(token_ids, context_length)
    a,b = test_dataset[0]
    assert a.tolist() == [0,1]
    assert b.tolist() ==[1,2]


def test_build_random_subset():
    context_length = 2
    token_ids = torch.arange(0, 10,1)
    train_dataset = NextTokenDataset(token_ids, context_length)
    subset_size = 3
    subset_oversize = 30
    # reproducibility
    output_1 = build_random_subset(subset_size=subset_size, seed=30, train_dataset=train_dataset)
    output_2 = build_random_subset(subset_size=subset_size, seed=30, train_dataset=train_dataset)
    output_out = build_random_subset(subset_size=subset_oversize, seed=30, train_dataset=train_dataset)
    
    assert output_1.indices == output_2.indices
    # Sampling without replacement
    assert (len(output_1.indices) == len(set(output_1)))
    # Subset size test
    assert (len(output_out) == 8)
