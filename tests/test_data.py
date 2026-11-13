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


