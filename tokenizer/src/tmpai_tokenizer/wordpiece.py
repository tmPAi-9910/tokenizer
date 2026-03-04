"""WordPiece tokenizer implementation."""

import re
from typing import List, Optional, Set, Dict, Tuple, Any


class WordPieceTokenizer:
    """
    WordPiece tokenizer for subword tokenization.
    
    WordPiece is similar to BPE but uses a greedy algorithm that
    builds vocabulary based on maximizing the likelihood of the
    training data. It's commonly used in BERT and other transformer models.
    
    Example:
        >>> wp = WordPieceTokenizer()
        >>> wp.train(corpus, vocab_size=30000)
        >>> tokens = wp.tokenize("unhappiness")
        >>> print(tokens)
        ['un', '##happiness']
    """
    
    def __init__(
        self,
        vocab: Optional[Any] = None,
        sensitivity: Optional[str] = None,
        vocab_size: int = 30000,
        min_frequency: int = 2,
        max_input_chars_per_word: int = 100,
        unknown_token: str = "[UNK]",
        max_sentence_length: int = 512,
    ):
        """
        Initialize WordPiece tokenizer.
        
        Args:
            vocab: Vocabulary instance
            sensitivity: Sensitivity level
            vocab_size: Target vocabulary size
            min_frequency: Minimum frequency for vocabulary
            max_input_chars_per_word: Maximum characters per word
            unknown_token: Token to use for unknown words
            max_sentence_length: Maximum sentence length
        """
        try:
            from .vocabulary import Vocabulary
        except ImportError:
            from vocabulary import Vocabulary
        
        self.vocab = vocab or Vocabulary()
        self.sensitivity = sensitivity
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.max_input_chars_per_word = max_input_chars_per_word
        self.unknown_token = unknown_token
        self.max_sentence_length = max_sentence_length
        
        # WordPiece-specific data
        self.vocab_set: Set[str] = set()
        self.vocab_freq: Dict[str, int] = {}
        self.unk_token_id: int = 0
    
    def train(
        self,
        corpus: List[str],
        vocab_size: Optional[int] = None,
        min_frequency: int = 2,
    ):
        """
        Train WordPiece on a corpus.
        
        Args:
            corpus: List of training texts
            vocab_size: Target vocabulary size
            min_frequency: Minimum frequency for tokens
        """
        vocab_size = vocab_size or self.vocab_size
        min_frequency = min_frequency or self.min_frequency
        
        # Count all tokens
        token_freq = {}
        for text in corpus:
            for word in text.split():
                word = word.strip()
                if word:
                    token_freq[word] = token_freq.get(word, 0) + 1
        
        # Build vocabulary from tokens
        vocab_tokens = []
        for token, freq in token_freq.items():
            if freq >= min_frequency:
                vocab_tokens.append(token)
        
        # Build character-level vocabulary
        vocab = set()
        for token in vocab_tokens:
            for char in token:
                vocab.add(char)
        
        # Add special tokens
        special_tokens = [
            self.unknown_token,
            "[PAD]",
            "[CLS]",
            "[SEP]",
            "[MASK]",
        ]
        for token in special_tokens:
            vocab.add(token)
        
        self.vocab_set = vocab
    
    def tokenize(self, text: str) -> List[int]:
        """
        Tokenize text using WordPiece.
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of token IDs
        """
        # Check for empty input
        if not text:
            return []
        
        # Tokenize
        tokens = self._tokenize_words(text)
        
        # Convert to IDs
        return [self._convert_token_to_id(t) for t in tokens]
    
    def _tokenize_words(self, text: str) -> List[str]:
        """Tokenize text into WordPiece tokens."""
        output_tokens = []
        
        for token in text.split():
            # Handle empty tokens
            if not token.strip():
                continue
            
            # Convert to characters
            chars = list(token)
            
            if len(chars) > self.max_input_chars_per_word:
                output_tokens.append(self.unknown_token)
                continue
            
            # Tokenize using WordPiece
            is_bad = False
            start = 0
            sub_tokens = []
            
            while start < len(chars):
                end = len(chars)
                cur_substr = None
                
                while start < end:
                    substr = ''.join(chars[start:end])
                    
                    if start > 0:
                        substr = '##' + substr
                    
                    if substr in self.vocab_set:
                        cur_substr = substr
                        break
                    
                    end -= 1
                
                if cur_substr is None:
                    is_bad = True
                    break
                
                sub_tokens.append(cur_substr)
                start = end
            
            if is_bad:
                output_tokens.append(self.unknown_token)
            else:
                output_tokens.extend(sub_tokens)
        
        return output_tokens
    
    def _convert_token_to_id(self, token: str) -> int:
        """Convert a token to its ID."""
        # Check if token is in vocabulary
        token_id = self.vocab.get_id(token)
        
        if token_id is not None:
            return token_id
        
        # Try without ## prefix
        if token.startswith('##'):
            token_id = self.vocab.get_id(token[2:])
            if token_id is not None:
                return token_id
        
        # Return unknown token ID
        return self.vocab.get_unknown_id()
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode WordPiece tokens back to text."""
        tokens = []
        prev_was_special = True
        
        for tid in token_ids:
            token = self.vocab.get_token(tid)
            if token:
                if token.startswith('##'):
                    tokens.append(token[2:])
                else:
                    if not prev_was_special:
                        tokens.append(' ')
                    tokens.append(token)
                    prev_was_special = True
            else:
                tokens.append('[UNK]')
                prev_was_special = False
        
        return ''.join(tokens)
    
    def batch_tokenize(self, texts: List[str]) -> List[List[int]]:
        """Tokenize a batch of texts."""
        return [self.tokenize(text) for text in texts]
    
    def get_max_sequence_length(self) -> int:
        """Get maximum sequence length."""
        return self.max_sentence_length
    
    def set_max_sequence_length(self, length: int):
        """Set maximum sequence length."""
        self.max_sentence_length = length
    
    def save(self, path: str):
        """Save WordPiece tokenizer to file."""
        import json
        
        data = {
            'vocab_size': self.vocab_size,
            'min_frequency': self.min_frequency,
            'max_input_chars_per_word': self.max_input_chars_per_word,
            'unknown_token': self.unknown_token,
            'vocab_set': list(self.vocab_set),
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'WordPieceTokenizer':
        """Load WordPiece tokenizer from file."""
        import json
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        tokenizer = cls(
            vocab_size=data['vocab_size'],
            min_frequency=data['min_frequency'],
            max_input_chars_per_word=data['max_input_chars_per_word'],
            unknown_token=data['unknown_token'],
        )
        tokenizer.vocab_set = set(data['vocab_set'])
        
        return tokenizer


# Import for type hints
from typing import Any
