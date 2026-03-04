"""TensorFlow integration for TmpAi tokenizer."""

from typing import List, Union, Optional, Dict
import numpy as np


class TmpAiTokenizerTensorFlow:
    """
    TensorFlow-compatible tokenizer for TmpAi.
    
    Provides seamless integration with TensorFlow/Keras training and inference pipelines.
    """
    
    def __init__(self, tokenizer):
        """
        Initialize TensorFlow tokenizer wrapper.
        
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
    ) -> Dict[np.ndarray]:
        """
        Tokenize text(s) and return TensorFlow tensors (as numpy arrays).
        
        Args:
            text: Input text or list of texts
            padding: Whether to pad sequences
            truncation: Whether to truncate sequences
            max_length: Maximum sequence length
            return_tensors: Return type ('tf' for TensorFlow)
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
        
        # Convert to numpy arrays
        result = {
            'input_ids': np.array(all_token_ids, dtype=np.int32),
        }
        
        if return_attention_mask or padding:
            result['attention_mask'] = np.array(
                all_attention_mask if padding else 
                [[1] * len(ids) for ids in all_token_ids],
                dtype=np.int32
            )
        
        if return_tensors == 'tf':
            try:
                import tensorflow as tf
                for key in result:
                    result[key] = tf.constant(result[key])
            except ImportError:
                pass  # Keep as numpy if TensorFlow not available
        
        return result
    
    def batch_encode_plus(
        self,
        texts: Union[str, List[str]],
        max_length: Optional[int] = None,
        padding: bool = False,
        truncation: bool = False,
        return_tensors: Optional[str] = None,
    ) -> Dict[np.ndarray]:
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
        token_ids: Union[List[int], np.ndarray],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs to text."""
        if isinstance(token_ids, np.ndarray):
            token_ids = token_ids.tolist()
        
        return self.tokenizer.decode(token_ids, skip_special_tokens)
    
    def decode_batch(
        self,
        token_ids: Union[List[List[int]], np.ndarray],
        skip_special_tokens: bool = True,
    ) -> List[str]:
        """Decode batch of token IDs."""
        if isinstance(token_ids, np.ndarray):
            token_ids = token_ids.tolist()
        
        return [self.decode(ids, skip_special_tokens) for ids in token_ids]
    
    def prepare_for_model(
        self,
        text: Union[str, List[str]],
        max_length: Optional[int] = None,
        padding: bool = False,
        truncation: bool = False,
        return_tensors: Optional[str] = None,
    ) -> Dict[np.ndarray]:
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
    
    def get_word_ids(self, text: str) -> List[Optional[int]]:
        """
        Get word IDs for each token.
        
        Returns a list mapping each token to its source word index.
        """
        result = self.tokenizer.tokenize(text)
        
        word_ids = []
        current_word_id = 0
        prev_position = 0
        
        for token in result.tokens:
            if token.start_position != prev_position:
                current_word_id += 1
                prev_position = token.start_position
            
            word_ids.append(current_word_id)
        
        return word_ids


class TmpAiTensorFlowDataset:
    """
    TensorFlow Dataset wrapper for tokenized data.
    """
    
    def __init__(
        self,
        tokenizer: TmpAiTokenizerTensorFlow,
        texts: List[str],
        labels: Optional[List[int]] = None,
        max_length: int = 512,
        batch_size: int = 32,
    ):
        """
        Initialize TensorFlow dataset.
        
        Args:
            tokenizer: TensorFlow tokenizer wrapper
            texts: List of input texts
            labels: Optional list of labels
            max_length: Maximum sequence length
            batch_size: Batch size
        """
        self.tokenizer = tokenizer
        self.texts = texts
        self.labels = labels
        self.max_length = max_length
        self.batch_size = batch_size
    
    def __iter__(self):
        """Iterate over batches."""
        batch_texts = []
        batch_labels = []
        
        for i, text in enumerate(self.texts):
            batch_texts.append(text)
            
            if self.labels is not None:
                batch_labels.append(self.labels[i])
            
            if len(batch_texts) >= self.batch_size:
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                )
                
                if self.labels is not None:
                    yield (encoded, batch_labels)
                else:
                    yield encoded
                
                batch_texts = []
                batch_labels = []
        
        # Yield remaining
        if batch_texts:
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            
            if self.labels is not None:
                yield (encoded, batch_labels)
            else:
                yield encoded
    
    def to_tf_dataset(self):
        """
        Convert to tf.data.Dataset.
        
        Requires TensorFlow to be installed.
        """
        try:
            import tensorflow as tf
            
            def generator():
                for batch in self:
                    if isinstance(batch, tuple):
                        yield batch[0], batch[1]
                    else:
                        yield batch
            
            # Get output signature
            sample = next(iter(self))
            
            if isinstance(sample, tuple):
                return tf.data.Dataset.from_generator(
                    generator,
                    output_signature=(
                        {
                            'input_ids': tf.TensorSpec(shape=(None, self.max_length), dtype=tf.int32),
                            'attention_mask': tf.TensorSpec(shape=(None, self.max_length), dtype=tf.int32),
                        },
                        tf.TensorSpec(shape=(None,), dtype=tf.int32),
                    )
                )
            else:
                return tf.data.Dataset.from_generator(
                    generator,
                    output_signature={
                        'input_ids': tf.TensorSpec(shape=(None, self.max_length), dtype=tf.int32),
                        'attention_mask': tf.TensorSpec(shape=(None, self.max_length), dtype=tf.int32),
                    }
                )
        
        except ImportError:
            raise ImportError("TensorFlow is required for this feature")


def create_tensorflow_tokenizer(tokenizer) -> TmpAiTokenizerTensorFlow:
    """Create TensorFlow-compatible tokenizer wrapper."""
    return TmpAiTokenizerTensorFlow(tokenizer)
