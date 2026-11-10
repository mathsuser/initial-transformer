"""
Using the GPT-2 tokenizer based on Byte-Pair Encoding (BPE) to tokenize a given corpus. 
The code does not implement the tokenizer from scratch but rather utilizes the pre-trained GPT-2 tokenizer from the Hugging Face Transformers library.
The tokenizer.py has a test file test_tokenizer.py that tests the functionality of the tokenizer and decoder functions. 
The test ensures that the tokenization and decoding processes work as expected, verifying that the decoded text matches the original input text.
"""

from transformers import AutoTokenizer

# 0. Load the GPT-2 tokenizer
tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")

# 1. Build the tokenizer module

def tokenize_text(text):
    """
    Tokenizes the input text using the GPT-2 tokenizer.

    Args:
        text (str): The input text to be tokenized.

    Returns:
        dict: A dictionary containing 'input_ids' and 'attention_mask'.
    """
    return tokenizer(text)


def decode_tokens(token_ids):
    """
    Decodes the token IDs back to the original text using the GPT-2 tokenizer.

    Args:
        token_ids (list): A list of token IDs to be decoded.

    Returns:
        str: The decoded text.
    """
    return tokenizer.decode(token_ids)

