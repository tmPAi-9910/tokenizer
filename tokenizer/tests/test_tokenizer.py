"""Tests for TmpAi Tokenizer."""

import unittest
import time
import tempfile
import os
from pathlib import Path


class TestTmpAiTokenizer(unittest.TestCase):
    """Test cases for TmpAiTokenizer."""
    
    def setUp(self):
        """Set up test fixtures."""
        from tmpai_tokenizer import TmpAiTokenizer, TokenizationMode, SensitivityLevel
        
        self.tokenizer = TmpAiTokenizer(
            mode=TokenizationMode.BPE,
            sensitivity=SensitivityLevel.BALANCED,
        )
        
        # Test data
        self.test_text = "Hello, world! This is a test."
        self.multilingual_texts = [
            "Hello, world!",
            "Hola, mundo!",
            "Bonjour, monde!",
            "你好，世界！",
        ]
        self.markdown_text = "## Heading\n\n**Bold text** and *italic text*\n\n[Link](https://example.com)"
        self.html_text = "<p>Hello, <strong>world</strong>!</p>"
        self.mixed_language = "Hello 你好 bonjour مرحبا"
        self.numeric_text = "The price is $123.45 and quantity is 500 units."
        self.emoji_text = "Hello 👋 world 🌍! 🚀"
    
    def test_basic_tokenization(self):
        """Test basic tokenization."""
        result = self.tokenizer.tokenize(self.test_text)
        
        self.assertIsNotNone(result)
        self.assertIsInstance(result.tokens, list)
        self.assertIsInstance(result.token_ids, list)
        self.assertGreater(len(result.token_ids), 0)
    
    def test_token_texts(self):
        """Test token texts are returned correctly."""
        result = self.tokenizer.tokenize(self.test_text)
        
        self.assertEqual(len(result.tokens), len(result.token_texts))
        self.assertEqual(len(result.tokens), len(result.token_ids))
    
    def test_position_mapping(self):
        """Test position mapping is correct."""
        result = self.tokenizer.tokenize(self.test_text)
        
        self.assertIsInstance(result.position_mapping, dict)
        for token_id in result.token_ids:
            self.assertIn(token_id, result.position_mapping)
    
    def test_encode_decode(self):
        """Test encode and decode round-trip."""
        token_ids = self.tokenizer.encode(self.test_text)
        decoded = self.tokenizer.decode(token_ids)
        
        self.assertIsInstance(token_ids, list)
        self.assertIsInstance(decoded, str)
        self.assertGreater(len(token_ids), 0)
    
    def test_special_tokens(self):
        """Test special tokens are added correctly."""
        result = self.tokenize("test")
        
        # Check for special tokens
        self.assertEqual(result.tokens[0].text, '<s>')
        self.assertEqual(result.tokens[-1].text, '</s>')
    
    def test_multilingual_tokenization(self):
        """Test tokenization of multiple languages."""
        for text in self.multilingual_texts:
            result = self.tokenizer.tokenize(text)
            self.assertGreater(len(result.token_ids), 0)
    
    def test_markdown_processing(self):
        """Test markdown text processing."""
        result = self.tokenizer.tokenize(
            self.markdown_text,
            preprocessing=True
        )
        
        # Markdown should be processed
        self.assertIsNotNone(result)
    
    def test_html_processing(self):
        """Test HTML text processing."""
        result = self.tokenizer.tokenize(
            self.html_text,
            preprocessing=True
        )
        
        # HTML tags should be removed
        self.assertIsNotNone(result)
    
    def test_numeric_tokenization(self):
        """Test numeric value tokenization."""
        result = self.tokenizer.tokenize(self.numeric_text)
        
        self.assertIsNotNone(result)
        # Should contain numeric tokens
        numeric_tokens = [t for t in result.token_texts if t.replace('.', '').isdigit()]
        self.assertGreater(len(numeric_tokens), 0)
    
    def test_emoji_tokenization(self):
        """Test emoji handling."""
        result = self.tokenizer.tokenize(self.emoji_text)
        
        self.assertIsNotNone(result)
    
    def test_mixed_language(self):
        """Test mixed-language text."""
        result = self.tokenizer.tokenize(self.mixed_language)
        
        self.assertIsNotNone(result)
        self.assertGreater(len(result.token_ids), 0)
    
    def test_empty_text(self):
        """Test empty text handling."""
        result = self.tokenizer.tokenize("")
        
        self.assertIsNotNone(result)
        # Should have special tokens
        self.assertGreaterEqual(len(result.token_ids), 2)
    
    def test_sensitivity_levels(self):
        """Test different sensitivity levels."""
        from tmpai_tokenizer import TmpAiTokenizer, SensitivityLevel
        
        texts = {
            SensitivityLevel.CONSERVATIVE: TmpAiTokenizer(
                sensitivity=SensitivityLevel.CONSERVATIVE
            ),
            SensitivityLevel.BALANCED: TmpAiTokenizer(
                sensitivity=SensitivityLevel.BALANCED
            ),
            SensitivityLevel.AGGRESSIVE: TmpAiTokenizer(
                sensitivity=SensitivityLevel.AGGRESSIVE
            ),
        }
        
        for sensitivity, tokenizer in texts.items():
            result = tokenizer.tokenize(self.test_text)
            self.assertIsNotNone(result)


class TestVocabulary(unittest.TestCase):
    """Test cases for Vocabulary class."""
    
    def setUp(self):
        """Set up test fixtures."""
        from tmpai_tokenizer import Vocabulary
        
        self.vocab = Vocabulary(vocab_size=1000)
    
    def test_add_token(self):
        """Test adding tokens to vocabulary."""
        token_id = self.vocab.add_token("hello")
        self.assertIsInstance(token_id, int)
        self.assertEqual(self.vocab.get_id("hello"), token_id)
    
    def test_get_token(self):
        """Test getting token from ID."""
        token_id = self.vocab.add_token("world")
        self.assertEqual(self.vocab.get_token(token_id), "world")
    
    def test_contains(self):
        """Test 'in' operator."""
        self.vocab.add_token("test")
        self.assertIn("test", self.vocab)
        self.assertNotIn("notexist", self.vocab)
    
    def test_vocab_size(self):
        """Test vocabulary size."""
        self.assertEqual(len(self.vocab), len(list(self.vocab)))
    
    def test_special_tokens(self):
        """Test special tokens."""
        self.assertEqual(self.vocab.get_unknown_id(), self.vocab.get_id('<unk>'))
        self.assertEqual(self.vocab.get_pad_id(), self.vocab.get_id('<pad>'))
    
    def test_save_load(self):
        """Test saving and loading vocabulary."""
        self.vocab.add_token("test")
        
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
            temp_path = f.name
        
        try:
            self.vocab.save(temp_path)
            loaded_vocab = Vocabulary.load(temp_path)
            
            self.assertEqual(len(self.vocab), len(loaded_vocab))
            self.assertIn("test", loaded_vocab)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


class TestBPETokenizer(unittest.TestCase):
    """Test cases for BPE tokenizer."""
    
    def setUp(self):
        """Set up test fixtures."""
        from tmpai_tokenizer import BPETokenizer, Vocabulary
        
        self.vocab = Vocabulary(vocab_size=1000)
        self.bpe = BPETokenizer(vocab=self.vocab)
    
    def test_basic_tokenization(self):
        """Test basic BPE tokenization."""
        tokens = self.bpe.tokenize("hello world")
        
        self.assertIsInstance(tokens, list)
    
    def test_train(self):
        """Test BPE training."""
        corpus = [
            "hello world",
            "this is a test",
            "hello this is",
        ]
        
        self.bpe.train(corpus, vocab_size=100)
        
        self.assertGreater(len(self.bpe.bpe_ranks), 0)
    
    def test_cache(self):
        """Test tokenization cache."""
        self.bpe.tokenize("hello")
        self.bpe.tokenize("hello")  # Should use cache
        
        # Cache should have entry
        self.assertIn("hello", self.bpe.cache)


class TestWordPieceTokenizer(unittest.TestCase):
    """Test cases for WordPiece tokenizer."""
    
    def setUp(self):
        """Set up test fixtures."""
        from tmpai_tokenizer import WordPieceTokenizer, Vocabulary
        
        self.vocab = Vocabulary(vocab_size=1000)
        self.wp = WordPieceTokenizer(vocab=self.vocab)
    
    def test_basic_tokenization(self):
        """Test basic WordPiece tokenization."""
        # Add token to vocab first
        self.vocab.add_token("hello")
        self.vocab.add_token("world")
        
        tokens = self.wp.tokenize("hello world")
        
        self.assertIsInstance(tokens, list)


class TestPerformanceMetrics(unittest.TestCase):
    """Test cases for performance metrics."""
    
    def setUp(self):
        """Set up test fixtures."""
        from tmpai_tokenizer import TmpAiTokenizer
        
        self.tokenizer = TmpAiTokenizer()
        
        # Generate test corpus
        self.test_texts = [
            "This is test sentence number {}".format(i)
            for i in range(100)
        ]
    
    def test_performance_metrics(self):
        """Test performance metrics tracking."""
        for text in self.test_texts:
            self.tokenizer.tokenize(text)
        
        metrics = self.tokenizer.get_performance_metrics()
        
        self.assertIn('total_tokens_processed', metrics)
        self.assertIn('tokens_per_second', metrics)
        self.assertGreater(metrics['total_tokens_processed'], 0)
    
    def test_reset_metrics(self):
        """Test resetting metrics."""
        self.tokenizer.tokenize("test")
        self.tokenizer.reset_metrics()
        
        metrics = self.tokenizer.get_performance_metrics()
        self.assertEqual(metrics['total_tokens_processed'], 0)


class TestCustomVocabulary(unittest.TestCase):
    """Test cases for custom vocabulary."""
    
    def test_custom_vocab(self):
        """Test custom vocabulary."""
        from tmpai_tokenizer import TmpAiTokenizer
        
        custom_vocab = {
            "medical": 1000,
            "diagnosis": 1001,
            "treatment": 1002,
        }
        
        tokenizer = TmpAiTokenizer(custom_vocab=custom_vocab)
        
        # Check custom tokens are in vocabulary
        self.assertEqual(tokenizer.vocab.get_id("medical"), 1000)
        self.assertEqual(tokenizer.vocab.get_id("diagnosis"), 1001)
        self.assertEqual(tokenizer.vocab.get_id("treatment"), 1002)


class TestEdgeCases(unittest.TestCase):
    """Test edge cases."""
    
    def setUp(self):
        """Set up test fixtures."""
        from tmpai_tokenizer import TmpAiTokenizer
        
        self.tokenizer = TmpAiTokenizer()
    
    def test_very_long_text(self):
        """Test very long text."""
        long_text = "word " * 10000
        
        start = time.time()
        result = self.tokenizer.tokenize(long_text)
        elapsed = time.time() - start
        
        self.assertIsNotNone(result)
        self.assertGreater(len(result.token_ids), 0)
    
    def test_special_characters(self):
        """Test special characters."""
        text = "@#$%^&*()_+-=[]{}|;':\",./<>?"
        
        result = self.tokenizer.tokenize(text)
        
        self.assertIsNotNone(result)
    
    def test_unicode_text(self):
        """Test unicode text."""
        text = "日本語テスト 한국어 테스트 Ελληνικά"
        
        result = self.tokenizer.tokenize(text)
        
        self.assertIsNotNone(result)


class TestPyTorchIntegration(unittest.TestCase):
    """Test PyTorch integration."""
    
    def test_pytorch_tokenizer(self):
        """Test PyTorch tokenizer wrapper."""
        from tmpai_tokenizer import TmpAiTokenizer
        from tmpai_tokenizer.pytorch import TmpAiTokenizerPyTorch
        
        tokenizer = TmpAiTokenizer()
        pt_tokenizer = TmpAiTokenizerPyTorch(tokenizer)
        
        result = pt_tokenizer("Hello world", return_tensors='pt')
        
        self.assertIn('input_ids', result)
        self.assertIsInstance(result['input_ids'].__class__.__module__, 'torch')
    
    def test_encode_decode_pytorch(self):
        """Test encode/decode with PyTorch tensors."""
        import torch
        
        from tmpai_tokenizer import TmpAiTokenizer
        from tmpai_tokenizer.pytorch import TmpAiTokenizerPyTorch
        
        tokenizer = TmpAiTokenizer()
        pt_tokenizer = TmpAiTokenizerPyTorch(tokenizer)
        
        # Encode
        encoded = pt_tokenizer("Hello world", return_tensors='pt')
        
        # Decode
        decoded = pt_tokenizer.decode(encoded['input_ids'][0])
        
        self.assertIsInstance(decoded, str)


class TestTensorFlowIntegration(unittest.TestCase):
    """Test TensorFlow integration."""
    
    def test_tensorflow_tokenizer(self):
        """Test TensorFlow tokenizer wrapper."""
        from tmpai_tokenizer import TmpAiTokenizer
        from tmpai_tokenizer.tensorflow import TmpAiTokenizerTensorFlow
        
        tokenizer = TmpAiTokenizer()
        tf_tokenizer = TmpAiTokenizerTensorFlow(tokenizer)
        
        result = tf_tokenizer("Hello world", return_tensors='np')
        
        self.assertIn('input_ids', result)
        self.assertIsInstance(result['input_ids'], list)


class TestTrainTokenizer(unittest.TestCase):
    """Test tokenizer training."""
    
    def test_train_on_corpus(self):
        """Test training tokenizer on corpus."""
        from tmpai_tokenizer import TmpAiTokenizer
        
        tokenizer = TmpAiTokenizer()
        
        corpus = [
            "The quick brown fox jumps over the lazy dog",
            "A journey of a thousand miles begins with a single step",
            "To be or not to be that is the question",
        ]
        
        tokenizer.train(corpus, vocab_size=100, min_frequency=1)
        
        # Should have tokens from corpus
        self.assertGreater(len(tokenizer.vocab), len(tokenizer.SPECIAL_TOKENS))


def run_tests():
    """Run all tests."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    test_classes = [
        TestTmpAiTokenizer,
        TestVocabulary,
        TestBPETokenizer,
        TestWordPieceTokenizer,
        TestPerformanceMetrics,
        TestCustomVocabulary,
        TestEdgeCases,
        TestPyTorchIntegration,
        TestTensorFlowIntegration,
        TestTrainTokenizer,
    ]
    
    for test_class in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(test_class))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    exit(0 if success else 1)
