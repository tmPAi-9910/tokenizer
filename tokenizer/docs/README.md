# TmpAi Tokenizer Documentation

A comprehensive tokenizer for the LLM TmpAi series, designed for efficient tokenization supporting multiple languages and various text formats.

## Features

- **Multi-language Support**: Handles English, Spanish, French, Mandarin, and more
- **Multiple Text Formats**: Processes plain text, HTML, and markdown
- **Flexible Tokenization Modes**: Word-level, BPE (Byte Pair Encoding), and WordPiece
- **Customizable Sensitivity**: Conservative, balanced, or aggressive tokenization
- **Custom Vocabulary**: Support for domain-specific vocabularies (medical, legal, etc.)
- **Framework Integration**: Native PyTorch and TensorFlow support

## Installation

### From Source

```bash
cd tokenizer
pip install -e .
```

### Requirements

- Python 3.8+
- (Optional) PyTorch for PyTorch integration
- (Optional) TensorFlow for TensorFlow integration

## Quick Start

```python
from tmpai_tokenizer import TmpAiTokenizer, create_tokenizer

# Basic usage
tokenizer = TmpAiTokenizer()
result = tokenizer.tokenize("Hello, world!")
print(result.token_texts)
# Output: ['<s>', 'Hello', ',', 'world', '!', '</s>']

# Encode to token IDs
token_ids = tokenizer.encode("Hello, world!")
print(token_ids)
# Output: [2, 345, 12, 567, 15, 3]

# Decode back to text
decoded = tokenizer.decode(token_ids)
print(decoded)
# Output: Hello, world!
```

## Configuration

### Tokenization Modes

Choose from three tokenization modes:

```python
from tmpai_tokenizer import TmpAiTokenizer, TokenizationMode

# Word-level tokenization
word_tokenizer = TmpAiTokenizer(mode=TokenizationMode.WORD)

# Byte Pair Encoding (BPE)
bpe_tokenizer = TmpAiTokenizer(mode=TokenizationMode.BPE)

# WordPiece (used in BERT)
wp_tokenizer = TmpAiTokenizer(mode=TokenizationMode.WORPIECE)
```

### Sensitivity Levels

Adjust tokenization aggressiveness:

```python
from tmpai_tokenizer import TmpAiTokenizer, SensitivityLevel

# Conservative: Fewer tokens, more conservative splitting
conservative = TmpAiTokenizer(sensitivity=SensitivityLevel.CONSERVATIVE)

# Balanced: Default approach
balanced = TmpAiTokenizer(sensitivity=SensitivityLevel.BALANCED)

# Aggressive: More tokens, aggressive splitting
aggressive = TmpAiTokenizer(sensitivity=SensitivityLevel.AGGRESSIVE)
```

### Custom Vocabulary

Add domain-specific vocabulary:

```python
custom_vocab = {
    "medical": 5000,
    "diagnosis": 5001,
    "treatment": 5002,
    "pharmaceutical": 5003,
}

tokenizer = TmpAiTokenizer(custom_vocab=custom_vocab)
```

Or use the factory function:

```python
tokenizer = create_tokenizer(
    mode="bpe",
    sensitivity="balanced",
    vocab_size=50000,
    custom_vocab=custom_vocab,
)
```

## Text Preprocessing

The tokenizer automatically handles:

### HTML Removal

```python
html_text = "<p>Hello, <strong>world</strong>!</p>"
result = tokenizer.tokenize(html_text, preprocessing=True)
# HTML tags are automatically removed
```

### Markdown Processing

```python
markdown_text = "## Heading\n\n**Bold** and *italic*"
result = tokenizer.tokenize(markdown_text, preprocessing=True)
# Markdown formatting is processed
```

### Unicode Normalization

Unicode characters are automatically normalized for consistent tokenization.

## Multi-language Support

```python
texts = [
    "Hello, world!",        # English
    "Hola, mundo!",         # Spanish
    "Bonjour, monde!",      # French
    "你好，世界！",         # Mandarin
    "مرحبا بالعالم",       # Arabic
]

for text in texts:
    result = tokenizer.tokenize(text)
    print(f"{text}: {len(result.token_ids)} tokens")
```

## Performance Metrics

Track tokenizer performance:

```python
# Tokenize multiple texts
for text in texts:
    tokenizer.tokenize(text)

# Get metrics
metrics = tokenizer.get_performance_metrics()
print(f"Tokens per second: {metrics['tokens_per_second']:.2f}")
print(f"Total processed: {metrics['total_tokens_processed']}")

# Reset metrics
tokenizer.reset_metrics()
```

## Training

Train on your own corpus:

```python
corpus = [
    "Your training text here",
    "Another training example",
    # ... more texts
]

tokenizer.train(
    corpus,
    vocab_size=30000,
    min_frequency=2,
)
```

## Saving and Loading

Save tokenizer for later use:

```python
# Save
tokenizer.save("tokenizer.json")

# Load
loaded_tokenizer = TmpAiTokenizer.load("tokenizer.json")
```

Or work directly with vocabulary:

```python
# Save vocabulary
tokenizer.vocab.save("vocabulary.json")

# Load vocabulary
vocab = Vocabulary.load("vocabulary.json")
```

## Framework Integration

### PyTorch

```python
import torch
from tmpai_tokenizer import TmpAiTokenizer
from tmpai_tokenizer.pytorch import TmpAiTokenizerPyTorch

# Create tokenizer
tokenizer = TmpAiTokenizer()
pt_tokenizer = TmpAiTokenizerPyTorch(tokenizer)

# Encode for PyTorch model
result = pt_tokenizer(
    "Hello, world!",
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors='pt',
)

# Result contains:
# {
#     'input_ids': tensor([[...]]),
#     'attention_mask': tensor([[...]]),
# }

# Decode
decoded = pt_tokenizer.decode(result['input_ids'][0])
```

### TensorFlow

```python
import numpy as np
from tmpai_tokenizer import TmpAiTokenizer
from tmpai_tokenizer.tensorflow import TmpAiTokenizerTensorFlow

# Create tokenizer
tokenizer = TmpAiTokenizer()
tf_tokenizer = TmpAiTokenizerTensorFlow(tokenizer)

# Encode for TensorFlow model
result = tf_tokenizer(
    "Hello, world!",
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors='np',
)

# Result contains:
# {
#     'input_ids': array([[...]], dtype=int32),
#     'attention_mask': array([[...]], dtype=int32),
# }

# Decode
decoded = tf_tokenizer.decode(result['input_ids'][0])
```

## Tokenization Algorithms

### Byte Pair Encoding (BPE)

BPE works by iteratively merging the most frequent character pairs in the training corpus. It produces subword units that allow handling of out-of-vocabulary words.

**Advantages:**
- Good for agglutinative languages
- Smaller vocabularies
- Handles unknown words well

**Trade-offs:**
- Requires training
- May produce non-intuitive splits

### WordPiece

WordPiece builds vocabulary by maximizing the likelihood of training data. It uses a greedy approach, adding tokens that maximize perplexity reduction.

**Advantages:**
- Used in BERT and many transformer models
- More linguistically motivated splits

**Trade-offs:**
- Slower tokenization
- Requires training corpus

### Word-level

Simple whitespace and punctuation-based tokenization.

**Advantages:**
- Fast
- Easy to understand
- No training required

**Trade-offs:**
- Large vocabularies
- Cannot handle OOV words

## API Reference

### TmpAiTokenizer

```python
TmpAiTokenizer(
    vocab=None,                    # Pre-built vocabulary
    mode=TokenizationMode.BPE,     # Tokenization mode
    sensitivity=SensitivityLevel.BALANCED,
    vocab_size=50000,              # Vocabulary size
    max_token_length=512,          # Max token length
    enable_subword=True,           # Enable subword tokenization
    custom_vocab=None,             # Custom vocabulary dict
    preprocessor=None,            # Custom preprocessor
)
```

#### Methods

- `tokenize(text, return_tokens=True, add_special_tokens=True, preprocessing=True)` - Tokenize text
- `encode(text, add_special_tokens=True, preprocessing=True)` - Encode to token IDs
- `decode(token_ids, skip_special_tokens=True)` - Decode to text
- `train(texts, vocab_size=None, min_frequency=2)` - Train on corpus
- `save(path)` - Save to file
- `load(path)` - Load from file
- `get_performance_metrics()` - Get performance metrics
- `reset_metrics()` - Reset performance metrics

### TokenizationResult

```python
@dataclass
class TokenizationResult:
    tokens: List[Token]           # List of Token objects
    token_ids: List[int]          # List of token IDs
    token_texts: List[str]        # List of token texts
    position_mapping: Dict[int, Tuple[int, int]]  # ID -> (start, end)
    metadata: Dict                # Additional metadata
```

### Token

```python
@dataclass
class Token:
    text: str                     # Token text
    token_id: int                 # Token ID
    start_position: int           # Start position in original text
    end_position: int             # End position in original text
    token_type: str = "word"      # Token type (word, subword, etc.)
```

## Examples

### Basic Tokenization

```python
from tmpai_tokenizer import TmpAiTokenizer

tokenizer = TmpAiTokenizer()

# Simple tokenization
result = tokenizer.tokenize("Hello, world!")
print(f"Tokens: {result.token_texts}")
print(f"IDs: {result.token_ids}")
print(f"Positions: {result.position_mapping}")
```

### Batch Processing

```python
texts = [
    "First text",
    "Second text",
    "Third text",
]

# Process multiple texts
results = [tokenizer.tokenize(text) for text in texts]

for text, result in zip(texts, results):
    print(f"{text}: {len(result.token_ids)} tokens")
```

### Custom Domain Vocabulary

```python
from tmpai_tokenizer import TmpAiTokenizer

# Medical domain vocabulary
medical_vocab = {
    "cardiovascular": 5000,
    "hypertension": 5001,
    "myocardial": 5002,
    "infarction": 5003,
}

tokenizer = TmpAiTokenizer(custom_vocab=medical_vocab)

# Tokenize medical text
result = tokenizer.tokenize("Patient has cardiovascular hypertension")
```

### Performance Benchmarking

```python
import time
from tmpai_tokenizer import TmpAiTokenizer

tokenizer = TmpAiTokenizer()

# Benchmark
test_text = "This is a test sentence for benchmarking " * 100

start = time.perf_counter()
for _ in range(100):
    result = tokenizer.tokenize(test_text)
elapsed = time.perf_counter() - start

tokens_per_sec = (len(result.token_ids) * 100) / elapsed
print(f"Performance: {tokens_per_sec:.2f} tokens/second")
```

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
