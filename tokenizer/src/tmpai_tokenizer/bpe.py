"""Byte Pair Encoding (BPE) tokenizer implementation."""

import re
from typing import List, Optional, Tuple, Dict, Any
from collections import Counter, defaultdict


class BPETokenizer:
    """
    Byte Pair Encoding tokenizer for subword tokenization.
    
    BPE works by iteratively merging the most frequent character pairs
    in a corpus to create subword units. This allows handling of
    out-of-vocabulary words by breaking them into known subwords.
    
    Example:
        >>> bpe = BPETokenizer()
        >>> bpe.train(corpus, vocab_size=10000)
        >>> tokens = bpe.tokenize("unhappiness")
        >>> print(tokens)
        ['un', 'happiness']
    """
    
    def __init__(
        self,
        vocab: Optional[Any] = None,
        sensitivity: Optional[str] = None,
        vocab_size: int = 10000,
        min_frequency: int = 2,
        max_sentence_length: int = 512,
    ):
        """
        Initialize BPE tokenizer.
        
        Args:
            vocab: Vocabulary instance
            sensitivity: Sensitivity level ('conservative', 'balanced', 'aggressive')
            vocab_size: Target vocabulary size for BPE
            min_frequency: Minimum frequency for merges
            max_sentence_length: Maximum length of sentences to tokenize
        """
        try:
            from .vocabulary import Vocabulary
        except ImportError:
            from vocabulary import Vocabulary
        
        self.vocab = vocab or Vocabulary()
        self.sensitivity = sensitivity
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.max_sentence_length = max_sentence_length
        
        # BPE-specific data
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        self.cache: Dict[str, List[str]] = {}
        self.byte_encoder = self._build_byte_encoder()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
    
    def _build_byte_encoder(self) -> Dict[int, str]:
        """Build encoder for bytes (handles UTF-8 characters)."""
        encoder = {}
        for i in range(256):
            encoder[i] = chr(i)
        
        # Add special tokens for common UTF-8 characters
        for i in range(128, 256):
            encoder[i] = f'Ġ{chr(i)}'
        
        return encoder
    
    def _get_pairs(
        self,
        word: List[str],
        min_frequency: int = 2,
    ) -> Dict[Tuple[str, str], int]:
        """Get frequency of character pairs in a word."""
        pairs = Counter()
        prev_char = word[0]
        for char in word[1:]:
            pairs[(prev_char, char)] += 1
            prev_char = char
        
        # Filter by minimum frequency
        return {pair: freq for pair, freq in pairs.items() if freq >= min_frequency}
    
    def _merge_pair(
        self,
        word: List[str],
        pair: Tuple[str, str],
    ) -> List[str]:
        """Merge a character pair in a word."""
        new_word = []
        i = 0
        while i < len(word):
            try:
                j = word.index(pair[0], i)
                new_word.extend(word[i:j])
                break
            except ValueError:
                new_word.extend(word[i:])
                i = len(word)
                break
            
            if (
                j < len(word) - 1 and
                word[j] == pair[0] and
                word[j + 1] == pair[1]
            ):
                new_word.append(''.join(pair))
                i = j + 2
            else:
                new_word.append(word[j])
                i = j + 1
        
        if i < len(word):
            new_word.extend(word[i:])
        
        return new_word
    
    def train(
        self,
        corpus: List[str],
        vocab_size: Optional[int] = None,
        min_frequency: int = 2,
    ):
        """
        Train BPE on a corpus of texts.
        
        Args:
            corpus:
            vocab_size: Target vocabulary size List of training texts
            min_frequency: Minimum pair frequency to consider
        """
        vocab_size = vocab_size or self.vocab_size
        min_frequency = min_frequency or self.min_frequency
        
        # Build initial vocabulary of characters
        vocab = set()
        for text in corpus:
            for char in text:
                vocab.add(char)
        
        # Initialize BPE ranks
        self.bpe_ranks = {}
        
        # Get all words with frequencies
        word_frequencies = Counter()
        for text in corpus:
            words = text.split()
            word_frequencies.update(words)
        
        # Build character vocabulary
        vocab = set()
        for word in word_frequencies:
            vocab.update(word)
        
        # Get all possible pairs
        pair_frequencies = Counter()
        for word, freq in word_frequencies.items():
            word_chars = list(word)
            for i in range(len(word_chars) - 1):
                pair = (word_chars[i], word_chars[i + 1])
                pair_frequencies[pair] += freq
        
        # Sort pairs by frequency
        sorted_pairs = sorted(
            pair_frequencies.items(),
            key=lambda x: (x[1], x[0]),
            reverse=True
        )
        
        # Assign ranks to pairs
        for (char1, char2), _ in sorted_pairs[:vocab_size]:
            if (char1, char2) not in self.bpe_ranks:
                self.bpe_ranks[(char1, char2)] = len(self.bpe_ranks)
    
    def tokenize(self, text: str) -> List[int]:
        """
        Tokenize text using BPE.
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of token IDs
        """
        # Check cache
        if text in self.cache:
            return [self.vocab.get_id(t) or 1 for t in self.cache[text]]
        
        # Tokenize into words
        tokens = self._tokenize_words(text)
        
        # Cache result
        self.cache[text] = tokens
        
        # Convert to IDs
        return [self.vocab.get_id(t) or 1 for t in tokens]
    
    def _tokenize_words(self, text: str) -> List[str]:
        """Tokenize text into BPE subwords."""
        # Split into words
        words = text.split()
        
        all_tokens = []
        
        for word in words:
            # Get characters
            chars = list(word)
            
            if len(chars) == 1:
                all_tokens.append(chars[0])
                continue
            
            # Find all pairs in order of BPE rank
            pairs = self._get_pairs(chars)
            
            while pairs:
                # Find the highest ranked pair
                min_rank = float('inf')
                pair_to_merge = None
                
                for pair, _ in pairs.items():
                    rank = self.bpe_ranks.get(pair, float('inf'))
                    if rank < min_rank:
                        min_rank = rank
                        pair_to_merge = pair
                
                if pair_to_merge is None or min_rank == float('inf'):
                    break
                
                # Merge the pair
                chars = self._merge_pair(chars, pair_to_merge)
                
                # Update pairs
                pairs = self._get_pairs(chars)
            
            # Add word tokens
            if chars:
                all_tokens.extend(chars)
        
        return all_tokens
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode BPE tokens back to text."""
        tokens = []
        for tid in token_ids:
            token = self.vocab.get_token(tid)
            if token:
                tokens.append(token)
        
        return ''.join(tokens)
    
    def get_vocab_size(self) -> int:
        """Get the BPE vocabulary size."""
        return len(self.bpe_ranks)
    
    def clear_cache(self):
        """Clear the tokenization cache."""
        self.cache.clear()
    
    def save(self, path: str):
        """Save BPE tokenizer to file."""
        import json
        
        data = {
            'bpe_ranks': {f"{k[0]}||{k[1]}": v for k, v in self.bpe_ranks.items()},
            'vocab_size': self.vocab_size,
            'min_frequency': self.min_frequency,
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'BPETokenizer':
        """Load BPE tokenizer from file."""
        import json
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        bpe_ranks = {}
        for k, v in data['bpe_ranks'].items():
            parts = k.split('||')
            bpe_ranks[(parts[0], parts[1])] = v
        
        tokenizer = cls(
            vocab_size=data['vocab_size'],
            min_frequency=data['min_frequency'],
        )
        tokenizer.bpe_ranks = bpe_ranks
        
        return tokenizer
