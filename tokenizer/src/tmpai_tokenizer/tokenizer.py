"""Main tokenizer implementation for TmpAi LLM series."""

import re
import time
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Union
from enum import Enum

from .vocabulary import Vocabulary
from .bpe import BPETokenizer
from .wordpiece import WordPieceTokenizer


class TokenizationMode(Enum):
    """Tokenization mode options."""
    WORD = "word"
    BPE = "bpe"
    WORPIECE = "wordpiece"


class SensitivityLevel(Enum):
    """Tokenization sensitivity levels."""
    CONSERVATIVE = "conservative"  # Fewer tokens, more conservative splitting
    BALANCED = "balanced"           # Default balanced approach
    AGGRESSIVE = "aggressive"       # More tokens, aggressive splitting


@dataclass
class Token:
    """Represents a single token with metadata."""
    text: str
    token_id: int
    start_position: int
    end_position: int
    token_type: str = "word"


@dataclass
class TokenizationResult:
    """Result of tokenization operation."""
    tokens: List[Token]
    token_ids: List[int]
    token_texts: List[str]
    position_mapping: Dict[int, Tuple[int, int]]  # token_id -> (start, end)
    metadata: Dict


class TextPreprocessor:
    """Handles text preprocessing for various formats."""
    
    def __init__(self):
        self.html_pattern = re.compile(r'<[^>]+>')
        self.markdown_patterns = [
            (re.compile(r'#{1,6}\s+(.*)$', re.MULTILINE), r'\1'),
            (re.compile(r'\*\*([^*]+)\*\*'), r'\1'),
            (re.compile(r'\*([^*]+)\*'), r'\1'),
            (re.compile(r'__([^_]+)__'), r'\1'),
            (re.compile(r'_([^_]+)_'), r'\1'),
            (re.compile(r'\[([^\]]+)\]\([^\)]+\)'), r'\1'),
            (re.compile(r'```[\s\S]*?```'), ''),
            (re.compile(r'`([^`]+)`'), r'\1'),
        ]
    
    def process_html(self, text: str, remove: bool = True) -> str:
        """Process HTML tags from text."""
        if remove:
            return self.html_pattern.sub('', text)
        return text
    
    def process_markdown(self, text: str) -> str:
        """Process markdown formatting from text."""
        result = text
        for pattern, replacement in self.markdown_patterns:
            result = pattern.sub(replacement, result)
        return result
    
    def normalize_unicode(self, text: str) -> str:
        """Normalize unicode characters."""
        import unicodedata
        return unicodedata.normalize('NFKC', text)
    
    def preprocess(self, text: str, 
                   remove_html: bool = True,
                   process_markdown: bool = True,
                   normalize_unicode: bool = True) -> str:
        """Apply all preprocessing steps."""
        if normalize_unicode:
            text = self.normalize_unicode(text)
        if process_markdown:
            text = self.process_markdown(text)
        if remove_html:
            text = self.process_html(text)
        return text


class TmpAiTokenizer:
    """
    Main tokenizer for LLM TmpAi series.
    
    Supports multiple languages, various text formats, and multiple
    tokenization strategies including word-level, BPE, and WordPiece.
    
    Features:
    - Multi-language support (English, Spanish, French, Mandarin, etc.)
    - Text format handling (plain text, HTML, markdown)
    - Multiple tokenization modes (word, BPE, WordPiece)
    - Customizable sensitivity levels
    - User-defined vocabulary support
    - Performance metrics tracking
    
    Example:
        >>> tokenizer = TmpAiTokenizer()
        >>> result = tokenizer.tokenize("Hello, world!")
        >>> print(result.token_texts)
        ['Hello', ',', 'world', '!']
    """
    
    DEFAULT_VOCAB_SIZE = 50000
    SPECIAL_TOKENS = {
        '<pad>': 0,
        '<unk>': 1,
        '<s>': 2,
        '</s>': 3,
        '<mask>': 4,
        '<eol>': 5,  # End of line
        '<eot>': 6,  # End of text
    }
    
    def __init__(
        self,
        vocab: Optional[Vocabulary] = None,
        mode: TokenizationMode = TokenizationMode.BPE,
        sensitivity: SensitivityLevel = SensitivityLevel.BALANCED,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        max_token_length: int = 512,
        enable_subword: bool = True,
        custom_vocab: Optional[Dict[str, int]] = None,
        preprocessor: Optional[TextPreprocessor] = None,
    ):
        """
        Initialize the TmpAi tokenizer.
        
        Args:
            vocab: Pre-built vocabulary. If None, creates a new one.
            mode: Tokenization mode (word, BPE, or wordpiece)
            sensitivity: Tokenization sensitivity level
            vocab_size: Size of vocabulary to create if not provided
            max_token_length: Maximum token length in characters
            enable_subword: Whether to enable subword tokenization
            custom_vocab: User-defined vocabulary for specialized domains
            preprocessor: Custom text preprocessor
        """
        self.mode = mode
        self.sensitivity = sensitivity
        self.max_token_length = max_token_length
        self.enable_subword = enable_subword
        
        # Initialize vocabulary
        if vocab is not None:
            self.vocab = vocab
        else:
            self.vocab = Vocabulary(vocab_size)
            self._build_default_vocabulary()
        
        # Apply custom vocabulary if provided
        if custom_vocab:
            self.vocab.add_tokens(custom_vocab)
        
        # Initialize preprocessor
        self.preprocessor = preprocessor or TextPreprocessor()
        
        # Initialize subword tokenizers
        self._init_subword_tokenizers()
        
        # Performance tracking
        self._tokens_processed = 0
        self._total_time = 0.0
    
    def _build_default_vocabulary(self):
        """Build default vocabulary with common tokens."""
        # Add special tokens first
        for token, idx in self.SPECIAL_TOKENS.items():
            self.vocab.add_token(token, idx)
        
        # Add common English words
        common_words = [
            'the', 'be', 'to', 'of', 'and', 'a', 'in', 'that', 'have', 'i',
            'it', 'for', 'not', 'on', 'with', 'he', 'as', 'you', 'do', 'at',
            'this', 'but', 'his', 'by', 'from', 'they', 'we', 'say', 'her', 'she',
            'or', 'an', 'will', 'my', 'one', 'all', 'would', 'there', 'their', 'what',
            'so', 'up', 'out', 'if', 'about', 'who', 'get', 'which', 'go', 'me',
            # Common punctuation
            '!', '?', '.', ',', ';', ':', "'", '"', '-', '(', ')', '[', ']',
            # Common numbers
            '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        ]
        
        idx = len(self.SPECIAL_TOKENS)
        for word in common_words:
            if word not in self.vocab:
                self.vocab.add_token(word, idx)
                idx += 1
    
    def _init_subword_tokenizers(self):
        """Initialize subword tokenizers."""
        if self.mode == TokenizationMode.BPE:
            self.subword_tokenizer = BPETokenizer(
                vocab=self.vocab,
                sensitivity=self.sensitivity
            )
        elif self.mode == TokenizationMode.WORPIECE:
            self.subword_tokenizer = WordPieceTokenizer(
                vocab=self.vocab,
                sensitivity=self.sensitivity
            )
        else:
            self.subword_tokenizer = None
    
    def _get_split_patterns(self) -> re.Pattern:
        """Get regex patterns based on sensitivity level."""
        if self.sensitivity == SensitivityLevel.CONSERVATIVE:
            # Split on whitespace and major punctuation only
            return re.compile(r'(\s+|[.,;:!?()\[\]{}]|\'[a-zA-Z]+|\"[^\"]+\")')
        elif self.sensitivity == SensitivityLevel.AGGRESSIVE:
            # Split on all whitespace and punctuation
            return re.compile(r'(\s+|[.,;:!?()\[\]{}\'\"\`\-])')
        else:  # BALANCED
            # Balanced splitting
            return re.compile(r'(\s+|[.,;:!?()\[\]{}]|[\'\"](?:[^\'\"\\]|\\.)*[\'\"]|[a-zA-Z]+\'[a-zA-Z]+)')
    
    def _tokenize_words(self, text: str) -> List[Tuple[str, int, int]]:
        """Tokenize text into words with position tracking."""
        pattern = self._get_split_patterns()
        
        tokens = []
        last_end = 0
        
        for match in pattern.finditer(text):
            # Add whitespace before match if there's a gap
            if match.start() > last_end:
                ws_text = text[last_end:match.start()]
                if ws_text:
                    tokens.append((ws_text, last_end, match.start()))
            
            # Add the matched token
            token_text = match.group(1)
            tokens.append((token_text, match.start(), match.end()))
            last_end = match.end()
        
        # Handle remaining text
        if last_end < len(text):
            tokens.append((text[last_end:], last_end, len(text)))
        
        return tokens
    
    def _tokenize_by_char_type(self, text: str) -> List[Tuple[str, int, int]]:
        """Tokenize based on character type changes."""
        if not text:
            return []
        
        tokens = []
        current_type = self._get_char_type(text[0])
        current_start = 0
        current_text = text[0]
        
        for i in range(1, len(text)):
            char_type = self._get_char_type(text[i])
            
            if char_type == current_type:
                current_text += text[i]
            else:
                tokens.append((current_text, current_start, i))
                current_type = char_type
                current_start = i
                current_text = text[i]
        
        tokens.append((current_text, current_start, len(text)))
        return tokens
    
    def _get_char_type(self, char: str) -> str:
        """Get the type of a character."""
        if char.isspace():
            return 'space'
        elif char.isdigit():
            return 'digit'
        elif char.isalpha():
            return 'alpha'
        elif char in '.,;:!?()[]{}':
            return 'punct'
        elif ord(char) > 127:  # Unicode characters (including emojis)
            return 'unicode'
        else:
            return 'other'
    
    def tokenize(
        self,
        text: str,
        return_tokens: bool = True,
        add_special_tokens: bool = True,
        preprocessing: bool = True,
    ) -> TokenizationResult:
        """
        Tokenize input text.
        
        Args:
            text: Input text to tokenize
            return_tokens: Whether to return Token objects
            add_special_tokens: Whether to add special tokens
            preprocessing: Whether to apply text preprocessing
            
        Returns:
            TokenizationResult with tokens, ids, and mappings
        """
        start_time = time.perf_counter()
        
        # Preprocess text if enabled
        if preprocessing:
            text = self.preprocessor.preprocess(text)
        
        # Get initial word tokens
        if self.sensitivity == SensitivityLevel.AGGRESSIVE:
            word_tokens = self._tokenize_by_char_type(text)
        else:
            word_tokens = self._tokenize_words(text)
        
        # Process tokens
        all_tokens = []
        token_ids = []
        position_mapping = {}
        
        # Add special start token if requested
        current_id = 0
        
        if add_special_tokens:
            start_token = self.vocab.get_token('<s>')
            if start_token is not None:
                all_tokens.append(Token(
                    text='<s>',
                    token_id=start_token,
                    start_position=0,
                    end_position=0,
                    token_type='special'
                ))
                token_ids.append(start_token)
                position_mapping[start_token] = (0, 0)
                current_id = 1
        
        # Tokenize each word
        for token_text, start_pos, end_pos in word_tokens:
            if not token_text.strip():
                # Whitespace - add as single token
                token_id = self.vocab.get_id(token_text)
                if token_id is None:
                    token_id = self.vocab.get_id('<unk>') or 0
                
                all_tokens.append(Token(
                    text=token_text,
                    token_id=token_id,
                    start_position=start_pos,
                    end_position=end_pos,
                    token_type='whitespace'
                ))
                token_ids.append(token_id)
                position_mapping[token_id] = (start_pos, end_pos)
                continue
            
            # Try to find token in vocabulary
            token_id = self.vocab.get_id(token_text)
            
            if token_id is not None:
                # Found in vocabulary
                all_tokens.append(Token(
                    text=token_text,
                    token_id=token_id,
                    start_position=start_pos,
                    end_position=end_pos,
                    token_type='word'
                ))
                token_ids.append(token_id)
                position_mapping[token_id] = (start_pos, end_pos)
            elif self.enable_subword and self.subword_tokenizer:
                # Use subword tokenization
                subword_ids = self.subword_tokenizer.tokenize(token_text)
                
                # Check if subword tokenization produced useful results
                # If all IDs are the same (unknown), don't use subword
                unique_ids = set(subword_ids)
                if len(unique_ids) == 1 and self.vocab.get_id('<unk>') in unique_ids:
                    # All subwords are unknown - use single unknown token
                    token_id = self.vocab.get_id('<unk>') or 1
                    all_tokens.append(Token(
                        text=token_text,
                        token_id=token_id,
                        start_position=start_pos,
                        end_position=end_pos,
                        token_type='unknown'
                    ))
                    token_ids.append(token_id)
                    position_mapping[token_id] = (start_pos, end_pos)
                else:
                    # Use subword tokens
                    for sid in subword_ids:
                        all_tokens.append(Token(
                            text=token_text,
                            token_id=sid,
                            start_position=start_pos,
                            end_position=end_pos,
                            token_type='subword'
                        ))
                        token_ids.append(sid)
                        position_mapping[sid] = (start_pos, end_pos)
            else:
                # Unknown token
                token_id = self.vocab.get_id('<unk>') or 1
                all_tokens.append(Token(
                    text=token_text,
                    token_id=token_id,
                    start_position=start_pos,
                    end_position=end_pos,
                    token_type='unknown'
                ))
                token_ids.append(token_id)
                position_mapping[token_id] = (start_pos, end_pos)
        
        # Add special end token if requested
        if add_special_tokens:
            end_token = self.vocab.get_token('</s>')
            if end_token is not None:
                all_tokens.append(Token(
                    text='</s>',
                    token_id=end_token,
                    start_position=len(text),
                    end_position=len(text),
                    token_type='special'
                ))
                token_ids.append(end_token)
                position_mapping[end_token] = (len(text), len(text))
        
        # Track performance
        elapsed = time.perf_counter() - start_time
        self._tokens_processed += len(token_ids)
        self._total_time += elapsed
        
        # Build result
        return TokenizationResult(
            tokens=all_tokens,
            token_ids=token_ids,
            token_texts=[t.text for t in all_tokens],
            position_mapping=position_mapping,
            metadata={
                'original_text': text,
                'num_tokens': len(token_ids),
                'tokenization_time': elapsed,
                'mode': self.mode.value,
                'sensitivity': self.sensitivity.value,
            }
        )
    
    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        preprocessing: bool = True,
    ) -> List[int]:
        """Encode text to token IDs."""
        result = self.tokenize(
            text,
            return_tokens=False,
            add_special_tokens=add_special_tokens,
            preprocessing=preprocessing,
        )
        return result.token_ids
    
    def decode(
        self,
        token_ids: List[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs back to text."""
        tokens = []
        for tid in token_ids:
            if skip_special_tokens and tid in [
                self.vocab.get_token('<pad>'),
                self.vocab.get_token('<s>'),
                self.vocab.get_token('</s>'),
                self.vocab.get_token('<mask>'),
            ]:
                continue
            
            token = self.vocab.get_token(tid)
            if token is not None:
                tokens.append(token)
            else:
                tokens.append('<unk>')
        
        # Join tokens, handling special cases
        text = ''
        for token in tokens:
            if token in ('<s>', '</s>', '<pad>', '<mask>', '<unk>'):
                continue
            text += token
        
        return text
    
    def get_performance_metrics(self) -> Dict:
        """Get tokenizer performance metrics."""
        avg_time = self._total_time / self._tokens_processed if self._tokens_processed > 0 else 0
        tokens_per_second = 1 / avg_time if avg_time > 0 else 0
        
        return {
            'total_tokens_processed': self._tokens_processed,
            'total_time': self._total_time,
            'average_tokenization_time': avg_time,
            'tokens_per_second': tokens_per_second,
        }
    
    def reset_metrics(self):
        """Reset performance metrics."""
        self._tokens_processed = 0
        self._total_time = 0.0
    
    def train(
        self,
        texts: List[str],
        vocab_size: Optional[int] = None,
        min_frequency: int = 2,
    ):
        """
        Train the tokenizer on a corpus of texts.
        
        Args:
            texts: List of training texts
            vocab_size: Target vocabulary size
            min_frequency: Minimum token frequency to keep
        """
        from collections import Counter
        
        vocab_size = vocab_size or self.vocab.vocab_size
        
        # Count all tokens
        token_counts = Counter()
        for text in texts:
            result = self.tokenize(text, add_special_tokens=False, preprocessing=True)
            token_counts.update(result.token_texts)
        
        # Build vocabulary from most common tokens
        self.vocab = Vocabulary(vocab_size)
        
        # Add special tokens
        for token, idx in self.SPECIAL_TOKENS.items():
            self.vocab.add_token(token, idx)
        
        # Add common tokens
        idx = len(self.SPECIAL_TOKENS)
        for token, count in token_counts.most_common(vocab_size - len(self.SPECIAL_TOKENS)):
            if count >= min_frequency and token not in self.vocab:
                self.vocab.add_token(token, idx)
                idx += 1
        
        # Reinitialize subword tokenizers with new vocabulary
        self._init_subword_tokenizers()
    
    def save(self, path: str):
        """Save tokenizer to disk."""
        import json
        
        data = {
            'vocab': self.vocab.to_dict(),
            'mode': self.mode.value,
            'sensitivity': self.sensitivity.value,
            'max_token_length': self.max_token_length,
            'enable_subword': self.enable_subword,
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    @classmethod
    def load(cls, path: str) -> 'TmpAiTokenizer':
        """Load tokenizer from disk."""
        import json
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        vocab = Vocabulary.from_dict(data['vocab'])
        
        return cls(
            vocab=vocab,
            mode=TokenizationMode(data['mode']),
            sensitivity=SensitivityLevel(data['sensitivity']),
            max_token_length=data['max_token_length'],
            enable_subword=data['enable_subword'],
        )


def create_tokenizer(
    mode: str = "bpe",
    sensitivity: str = "balanced",
    vocab_size: int = 50000,
    custom_vocab: Optional[Dict[str, int]] = None,
) -> TmpAiTokenizer:
    """
    Factory function to create a TmpAi tokenizer.
    
    Args:
        mode: Tokenization mode ('word', 'bpe', or 'wordpiece')
        sensitivity: Sensitivity level ('conservative', 'balanced', 'aggressive')
        vocab_size: Vocabulary size
        custom_vocab: Custom vocabulary dictionary
        
    Returns:
        Configured TmpAiTokenizer instance
    """
    mode_map = {
        'word': TokenizationMode.WORD,
        'bpe': TokenizationMode.BPE,
        'wordpiece': TokenizationMode.WORPIECE,
    }
    
    sensitivity_map = {
        'conservative': SensitivityLevel.CONSERVATIVE,
        'balanced': SensitivityLevel.BALANCED,
        'aggressive': SensitivityLevel.AGGRESSIVE,
    }
    
    return TmpAiTokenizer(
        mode=mode_map.get(mode, TokenizationMode.BPE),
        sensitivity=sensitivity_map.get(sensitivity, SensitivityLevel.BALANCED),
        vocab_size=vocab_size,
        custom_vocab=custom_vocab,
    )
