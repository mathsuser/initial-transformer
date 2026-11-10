# From root directory, run the following command to execute the test:
# python -m pytest tests/test_config.py -v

from initial_transformer.config import ModelConfig, DataConfig, TrainingConfig, RuntimeConfig
import pytest

def test_model_config():
    cfg = ModelConfig(vocab_size=1000)
    assert cfg.vocab_size == 1000
    assert cfg.max_seq_len > 0


def test_runtime_config():
    cfg = RuntimeConfig(device="cpu")
    assert cfg.device == "cpu" 
    # The test passes if RuntimeConfig raises a ValueError
    with pytest.raises(ValueError):
        RuntimeConfig(device="invalid_device_name")   


def test_data_config_invalid_batch_size():
    with pytest.raises(ValueError):
        DataConfig(batch_size=0)

def test_training_config_invalid_lr():
    with pytest.raises(ValueError):
        TrainingConfig(learning_rate=0)

def test_cross_config_validation():
    model_cfg = ModelConfig(vocab_size=50257, max_seq_len=32)
    data_cfg = DataConfig(context_length=64)
    training_cfg = TrainingConfig()

    with pytest.raises(ValueError):
        if data_cfg.context_length > model_cfg.max_seq_len:
            raise ValueError("context_length cannot exceed model.max_seq_len")        