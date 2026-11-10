# From root directory, run the following command to execute the test:
# python -m pytest tests/test_tokenizer.py -v

from initial_transformer.tokenizer import tokenize_text, decode_tokens

def test_tokenize_text():
    text = "Hello, world!"
    result = tokenize_text(text)

    assert len(result["input_ids"]) > 0
    assert result["attention_mask"] == [1] * len(result["input_ids"])
    assert decode_tokens(result["input_ids"]) == text

