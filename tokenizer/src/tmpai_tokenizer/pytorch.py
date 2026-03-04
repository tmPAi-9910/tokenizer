"""PyTorch integration for TmpAi tokenizer."""

from typing import List, Union, Optional, Dict
import torch
from torch import Tensor


class TmpAiTokenizerPyTorch:
    """
    PyTorch-compatible tokenizer for TmpAi.
    
    Provides seamless integration with PyTorch training and inference pipelines.
    """
    
    def __init__(self, tokenizer):
        """
        Initialize PyTorch tokenizer wrapper.
        
        Args:
            tokenizer: TmpAiTokenizer instance
        """
        self.tokenizer = tokenizer
    
    def __call__(
        self,
        text: Union[str, List[str]],
        padding: bool = False,
        truncation: bool = False,
        max_length: Optional[int] = None,
        return_tensors: Optional[str] = None,
        return_attention_mask: bool = True,
    ) -> Dict[str, Tensor]:
        """
        Tokenize text(s) and return PyTorch tensors.
        
        Args:
            text: Input text or list of texts
            padding: Whether to pad sequences
            truncation: Whether to truncate sequences
            max_length: Maximum sequence length
            return_tensors: Return type ('pt' for PyTorch)
            return_attention_mask: Whether to return attention mask
            
        Returns:
            Dictionary with input_ids, attention_mask, etc.
        """
        # Handle single text or batch
        is_batch = isinstance(text, list)
        if not is_batch:
            text = [text]
        
        # Tokenize all texts
        all_token_ids = []
        all_attention_mask = []
        
        max_len = 0
        
        for txt in text:
            # Encode with special tokens
            token_ids = self.tokenizer.encode(
                txt,
                add_special_tokens=True,
                preprocessing=True,
            )
            
            # Truncate if needed
            if truncation and max_length and len(token_ids) > max_length:
                token_ids = token_ids[:max_length]
            
            all_token_ids.append(token_ids)
            max_len = max(max_len, len(token_ids))
        
        # Pad if needed
        if padding:
            pad_token_id = self.tokenizer.vocab.get_pad_id()
            
            for i, token_ids in enumerate(all_token_ids):
                padding_length = max_len - len(token_ids)
                
                if padding_length > 0:
                    token_ids = token_ids + [pad_token_id] * padding_length
                    attention_mask = [1] * (max_len - padding_length) + [0] * padding_length
                else:
                    attention_mask = [1] * max_len
                
                all_token_ids[i] = token_ids
                all_attention_mask.append(attention_mask)
        
        # Convert to tensors
        result = {
            'input_ids': torch.tensor(all_token_ids, dtype=torch.long),
        }
        
        if return_attention_mask or padding:
            result['attention_mask'] = torch.tensor(
                all_attention_mask if padding else 
                [[1] * len(ids) for ids in all_token_ids],
                dtype=torch.long
            )
        
        if return_tensors == 'pt':
            return result
        
        return result
    
    def batch_encode_plus(
        self,
        texts: Union[str, List[str]],
        max_length: Optional[int] = None,
        padding: bool = False,
        truncation: bool = False,
        return_tensors: Optional[str] = None,
    ) -> Dict[str, Tensor]:
        """Encode batch of texts."""
        return self(
            text=texts,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors=return_tensors,
        )
    
    def decode(
        self,
        token_ids: Union[List[int], Tensor],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs to text."""
        if isinstance(token_ids, Tensor):
            token_ids = token_ids.tolist()
        
        return self.tokenizer.decode(token_ids, skip_special_tokens)
    
    def decode_batch(
        self,
        token_ids: Union[List[List[int]], Tensor],
        skip_special_tokens: bool = True,
    ) -> List[str]:
        """Decode batch of token IDs."""
        if isinstance(token_ids, Tensor):
            token_ids = token_ids.tolist()
        
        return [self.decode(ids, skip_special_tokens) for ids in token_ids]
    
    def prepare_for_model(
        self,
        text: Union[str, List[str]],
        max_length: Optional[int] = None,
        padding: bool = False,
        truncation: bool = False,
        return_tensors: Optional[str] = None,
    ) -> Dict[str, Tensor]:
        """
        Prepare text for model input.
        
        Combines encoding and preparation in one step.
        """
        return self(
            text=text,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors=return_tensors,
            return_attention_mask=True,
        )


class TmpAiDataCollator:
    """
    Data collator for batching tokenized inputs.
    """
    
    def __init__(
        self,
        tokenizer: TmpAiTokenizerPyTorch,
        padding: bool = True,
        max_length: Optional[int] = None,
        pad_to_multiple_of: Optional[int] = None,
    ):
        """
        Initialize data collator.
        
        Args:
            tokenizer: PyTorch tokenizer wrapper
            padding: Whether to pad sequences
            max_length: Maximum sequence length
            pad_to_multiple_of: Pad to multiple of this value
        """
        self.tokenizer = tokenizer
        self.padding = padding
        self.max_length = max_length
        self.pad_to_multiple_of = pad_to_multiple_of
    
    def __call__(self, features: List[Dict]) -> Dict[str, Tensor]:
        """Collate batch of features."""
        # Extract input IDs and attention masks
        batch_input_ids = []
        batch_attention_mask = []
        
        for feature in features:
            if 'input_ids' in feature:
                batch_input_ids.append(feature['input_ids'])
            if 'attention_mask' in feature:
                batch_attention_mask.append(feature['attention_mask'])
        
        # Pad sequences
        if self.padding:
            max_len = self.max_length
            
            if max_len is None:
                max_len = max(len(ids) for ids in batch_input_ids)
            
            if self.pad_to_multiple_of:
                max_len = ((max_len + self.pad_to_multiple_of - 1) // 
                          self.pad_to_multiple_of) * self.pad_to_multiple_of
            
            pad_token_id = self.tokenizer.tokenizer.vocab.get_pad_id()
            
            padded_input_ids = []
            padded_attention_mask = []
            
            for ids in batch_input_ids:
                padding_length = max_len - len(ids)
                
                if padding_length > 0:
                    padded_ids = ids + [pad_token_id] * padding_length
                    mask = [1] * (max_len - padding_length) + [0] * padding_length
                else:
                    padded_ids = ids[:max_len]
                    mask = [1] * max_len
                
                padded_input_ids.append(padded_ids)
                padded_attention_mask.append(mask)
            
            return {
                'input_ids': torch.tensor(padded_input_ids, dtype=torch.long),
                'attention_mask': torch.tensor(padded_attention_mask, dtype=torch.long),
            }
        
        return {
            'input_ids': torch.tensor(batch_input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(batch_attention_mask, dtype=torch.long),
        }


def create_pytorch_tokenizer(tokenizer) -> TmpAiTokenizerPyTorch:
    """Create PyTorch-compatible tokenizer wrapper."""
    return TmpAiTokenizerPyTorch(tokenizer)
