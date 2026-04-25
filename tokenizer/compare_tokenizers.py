"""This script loads different tokenizers and compares their tokenization results on a sample text."""

from transformers import AutoTokenizer

def print_tokenization_results(tokenizer_name, text):
    """Loads the specified tokenizer and prints the tokenization results."""
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    print(f'Tokenizer: {tokenizer_name}, Vocab Size: {len(tokenizer)}')
    token_ids = tokenizer(text).input_ids
    return token_ids, tokenizer


if __name__ == "__main__":
    sample_text = "Hello, how are you doing today? This is a test of different tokenizers."
    
    # List of tokenizer names to compare
    tokenizer_names = [
        'bert-base-uncased',
        'gpt2',
        'xlm-roberta-base'
    ]
    
    for name in tokenizer_names:
        token_ids, tokenizer = print_tokenization_results(name, sample_text)
        print(f'Token IDs: {token_ids}\n')
        decoded = tokenizer.decode(token_ids)
        print(f'Decoded Text: {decoded}\n{"-"*50}\n')
