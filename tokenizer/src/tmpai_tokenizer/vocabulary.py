"""Vocabulary management for the tokenizer."""

from typing import Dict, List, Optional, Tuple, Union
from collections import OrderedDict
import json


class Vocabulary:
    """
    Vocabulary class for storing and managing tokens.
    
    Supports efficient token-to-id and id-to-token mappings,
    with support for special tokens and custom vocabularies.
    """
    
    def __init__(
        self,
        vocab_size: int = 50000,
        token_to_id: Optional[Dict[str, int]] = None,
        id_to_token: Optional[Dict[int, str]] = None,
    ):
        """
        Initialize vocabulary.
        
        Args:
            vocab_size: Maximum vocabulary size
            token_to_id: Optional pre-built token to ID mapping
            id_to_token: Optional pre-built ID to token mapping
        """
        self.vocab_size = vocab_size
        
        if token_to_id is not None and id_to_token is not None:
            self._token_to_id = token_to_id
            self._id_to_token = id_to_token
        else:
            self._token_to_id = {}
            self._id_to_token = {}
        
        self._next_id = max(self._id_to_token.keys(), default=-1) + 1
    
    def add_token(self, token: str, token_id: Optional[int] = None) -> int:
        """
        Add a token to the vocabulary.
        
        Args:
            token: The token string to add
            token_id: Optional specific ID to assign
            
        Returns:
            The ID assigned to the token
        """
        if token in self._token_to_id:
            return self._token_to_id[token]
        
        if token_id is not None:
            self._token_to_id[token] = token_id
            self._id_to_token[token_id] = token
            if token_id >= self._next_id:
                self._next_id = token_id + 1
        else:
            self._token_to_id[token] = self._next_id
            self._id_to_token[self._next_id] = token
            self._next_id += 1
        
        return self._token_to_id[token]
    
    def add_tokens(self, tokens: Union[List[str], Dict[str, int]]) -> List[int]:
        """
        Add multiple tokens to the vocabulary.
        
        Args:
            tokens: List of tokens or dict of {token: id}
            
        Returns:
            List of assigned IDs
        """
        if isinstance(tokens, dict):
            return [self.add_token(t, idx) for t, idx in tokens.items()]
        return [self.add_token(t) for t in tokens]
    
    def get_id(self, token: str) -> Optional[int]:
        """Get the ID for a token."""
        return self._token_to_id.get(token)
    
    def get_token(self, token_id: int) -> Optional[str]:
        """Get the token for an ID."""
        return self._id_to_token.get(token_id)
    
    def __contains__(self, token: str) -> bool:
        """Check if token exists in vocabulary."""
        return token in self._token_to_id
    
    def __getitem__(self, token: str) -> int:
        """Get token ID, raising KeyError if not found."""
        if token not in self._token_to_id:
            raise KeyError(f"Token '{token}' not in vocabulary")
        return self._token_to_id[token]
    
    def __len__(self) -> int:
        """Return vocabulary size."""
        return len(self._token_to_id)
    
    def __iter__(self):
        """Iterate over tokens."""
        return iter(self._token_to_id.keys())
    
    def items(self) -> List[Tuple[str, int]]:
        """Return all (token, id) pairs."""
        return list(self._token_to_id.items())
    
    def ids(self) -> List[int]:
        """Return all IDs."""
        return list(self._id_to_token.keys())
    
    def tokens(self) -> List[str]:
        """Return all tokens."""
        return list(self._token_to_id.keys())
    
    def get_unknown_id(self) -> int:
        """Get the ID for unknown tokens."""
        return self._token_to_id.get('<unk>', 1)
    
    def get_pad_id(self) -> int:
        """Get the ID for padding tokens."""
        return self._token_to_id.get('<pad>', 0)
    
    def get_special_ids(self) -> List[int]:
        """Get IDs of all special tokens."""
        special_tokens = ['<pad>', '<unk>', '<s>', '</s>', '<mask>', '<eol>', '<eot>']
        return [self._token_to_id.get(t, -1) for t in special_tokens if t in self._token_to_id]
    
    def to_dict(self) -> Dict:
        """Convert vocabulary to dictionary for serialization."""
        return {
            'vocab_size': self.vocab_size,
            'token_to_id': self._token_to_id,
            'id_to_token': {str(k): v for k, v in self._id_to_token.items()},
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Vocabulary':
        """Create vocabulary from dictionary."""
        token_to_id = data['token_to_id']
        id_to_token = {int(k): v for k, v in data['id_to_token'].items()}
        
        return cls(
            vocab_size=data['vocab_size'],
            token_to_id=token_to_id,
            id_to_token=id_to_token,
        )
    
    def save(self, path: str):
        """Save vocabulary to file."""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def load(cls, path: str) -> 'Vocabulary':
        """Load vocabulary from file."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    def trim(self, vocab_size: Optional[int] = None):
        """
        Trim vocabulary to specified size.
        
        Keeps the most frequently used tokens.
        """
        if vocab_size is None:
            vocab_size = self.vocab_size
        
        # Get current tokens sorted by ID
        sorted_tokens = sorted(self._token_to_id.items(), key=lambda x: x[1])
        
        # Keep only the first vocab_size tokens
        trimmed = sorted_tokens[:vocab_size]
        
        self._token_to_id = dict(trimmed)
        self._id_to_token = {v: k for k, v in trimmed}
        self._next_id = len(self._token_to_id)
        self.vocab_size = vocab_size
    
    def merge(self, other: 'Vocabulary', offset: int = 0):
        """
        Merge another vocabulary into this one.
        
        Args:
            other: Vocabulary to merge
            offset: Starting ID offset for merged tokens
        """
        for token, token_id in other._token_to_id.items():
            if token not in self._token_to_id:
                new_id = token_id + offset
                self._token_to_id[token] = new_id
                self._id_to_token[new_id] = token
                if new_id >= self._next_id:
                    self._next_id = new_id + 1
    
    def get_frequency_info(self, texts: List[str], tokenizer) -> Dict[str, int]:
        """
        Get frequency information for tokens in given texts.
        
        Args:
            texts: List of texts to analyze
            tokenizer: Tokenizer to use
            
        Returns:
            Dictionary of token frequencies
        """
        from collections import Counter
        
        all_tokens = []
        for text in texts:
            result = tokenizer.tokenize(text, add_special_tokens=False)
            all_tokens.extend(result.token_texts)
        
        return dict(Counter(all_tokens).most_common())
    
    def coverage(self, texts: List[str], tokenizer) -> float:
        """
        Calculate vocabulary coverage for given texts.
        
        Args:
            texts: List of texts to analyze
            tokenizer: Tokenizer to use
            
        Returns:
            Coverage ratio (0.0 to 1.0)
        """
        unique_tokens = set()
        total_tokens = 0
        
        for text in texts:
            result = tokenizer.tokenize(text, add_special_tokens=False)
            unique_tokens.update(result.token_texts)
            total_tokens += len(result.token_texts)
        
        covered = len(unique_tokens & set(self._token_to_id.keys()))
        return covered / total_tokens if total_tokens > 0 else 0.0


class AdaptiveVocabulary(Vocabulary):
    """
    Vocabulary that can dynamically expand during tokenization.
    
    Useful for online learning scenarios.
    """
    
    def __init__(
        self,
        vocab_size: int = 50000,
        initial_vocab: Optional[Dict[str, int]] = None,
        max_expansion: int = 10000,
    ):
        super().__init__(vocab_size, token_to_id=initial_vocab)
        self.max_expansion = max_expansion
        self._expanded_count = 0
        self._unknown_count = 0
    
    def add_token(self, token: str, token_id: Optional[int] = None) -> int:
        """Add token, expanding vocabulary if needed."""
        if token in self._token_to_id:
            return self._token_to_id[token]
        
        # Check if we can expand
        if self._expanded_count < self.max_expansion:
            self._expanded_count += 1
            return super().add_token(token, token_id)
        
        # Return unknown token ID
        self._unknown_count += 1
        return self.get_unknown_id()
    
    def get_expansion_info(self) -> Dict:
        """Get information about vocabulary expansion."""
        return {
            'original_size': self.vocab_size,
            'expanded_count': self._expanded_count,
            'total_size': len(self._token_to_id),
            'unknown_count': self._unknown_count,
            'expansion_ratio': self._expanded_count / self.max_expansion,
        }
