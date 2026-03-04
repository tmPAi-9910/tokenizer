"""Command-line interface for TmpAi Tokenizer."""

import argparse
import sys
import json
from pathlib import Path

from tmpai_tokenizer import TmpAiTokenizer, create_tokenizer
from tmpai_tokenizer.tokenizer import TokenizationMode, SensitivityLevel


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='TmpAi Tokenizer - Tokenize text for LLM TmpAi series'
    )
    
    # Main operation
    parser.add_argument(
        'operation',
        choices=['tokenize', 'encode', 'decode', 'train', 'benchmark'],
        help='Operation to perform'
    )
    
    # Input options
    parser.add_argument(
        '-i', '--input',
        type=str,
        help='Input file (default: stdin)'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        help='Output file (default: stdout)'
    )
    
    # Tokenizer options
    parser.add_argument(
        '-m', '--mode',
        type=str,
        choices=['word', 'bpe', 'wordpiece'],
        default='bpe',
        help='Tokenization mode (default: bpe)'
    )
    
    parser.add_argument(
        '-s', '--sensitivity',
        type=str,
        choices=['conservative', 'balanced', 'aggressive'],
        default='balanced',
        help='Tokenization sensitivity (default: balanced)'
    )
    
    parser.add_argument(
        '-v', '--vocab-size',
        type=int,
        default=50000,
        help='Vocabulary size (default: 50000)'
    )
    
    # Output format
    parser.add_argument(
        '-f', '--format',
        type=str,
        choices=['text', 'json', 'ids'],
        default='text',
        help='Output format (default: text)'
    )
    
    # Training options
    parser.add_argument(
        '--train-file',
        type=str,
        help='Training corpus file (for train operation)'
    )
    
    parser.add_argument(
        '--save-vocab',
        type=str,
        help='Save vocabulary to file'
    )
    
    # Special options
    parser.add_argument(
        '--no-special-tokens',
        action='store_true',
        help='Do not add special tokens'
    )
    
    parser.add_argument(
        '--no-preprocessing',
        action='store_true',
        help='Disable text preprocessing'
    )
    
    args = parser.parse_args()
    
    # Create tokenizer
    tokenizer = create_tokenizer(
        mode=args.mode,
        sensitivity=args.sensitivity,
        vocab_size=args.vocab_size,
    )
    
    # Read input
    if args.input:
        with open(args.input, 'r', encoding='utf-8') as f:
            input_text = f.read().strip()
    else:
        input_text = sys.stdin.read().strip()
    
    # Process
    output = None
    
    if args.operation == 'tokenize':
        result = tokenizer.tokenize(
            input_text,
            add_special_tokens=not args.no_special_tokens,
            preprocessing=not args.no_preprocessing,
        )
        
        if args.format == 'text':
            output = ' '.join(result.token_texts)
        elif args.format == 'json':
            output = json.dumps({
                'tokens': result.token_texts,
                'ids': result.token_ids,
                'metadata': result.metadata,
            }, indent=2)
        else:  # ids
            output = ' '.join(map(str, result.token_ids))
    
    elif args.operation == 'encode':
        token_ids = tokenizer.encode(
            input_text,
            add_special_tokens=not args.no_special_tokens,
            preprocessing=not args.no_preprocessing,
        )
        
        if args.format == 'ids':
            output = ' '.join(map(str, token_ids))
        else:
            output = json.dumps(token_ids, indent=2)
    
    elif args.operation == 'decode':
        # Parse token IDs
        try:
            if args.format == 'json':
                token_ids = json.loads(input_text)
            else:
                token_ids = list(map(int, input_text.split()))
            
            output = tokenizer.decode(
                token_ids,
                skip_special_tokens=args.no_special_tokens,
            )
        except (ValueError, json.JSONDecodeError) as e:
            print(f"Error parsing token IDs: {e}", file=sys.stderr)
            sys.exit(1)
    
    elif args.operation == 'train':
        if not args.train_file:
            print("Error: --train-file required for train operation", file=sys.stderr)
            sys.exit(1)
        
        # Read training corpus
        with open(args.train_file, 'r', encoding='utf-8') as f:
            corpus = [line.strip() for line in f if line.strip()]
        
        # Train tokenizer
        tokenizer.train(corpus, vocab_size=args.vocab_size)
        
        if args.save_vocab:
            tokenizer.save(args.save_vocab)
            output = f"Trained on {len(corpus)} lines, vocabulary size: {len(tokenizer.vocab)}"
        else:
            output = f"Trained on {len(corpus)} lines, vocabulary size: {len(tokenizer.vocab)}"
    
    elif args.operation == 'benchmark':
        import time
        
        # Run benchmark
        iterations = 100
        start = time.perf_counter()
        
        for _ in range(iterations):
            tokenizer.tokenize(input_text)
        
        elapsed = time.perf_counter() - start
        result = tokenizer.tokenize(input_text)
        
        tokens_per_sec = (len(result.token_ids) * iterations) / elapsed
        
        output = json.dumps({
            'iterations': iterations,
            'total_time': elapsed,
            'avg_time': elapsed / iterations,
            'tokens_per_second': tokens_per_sec,
            'tokens_per_iteration': len(result.token_ids),
        }, indent=2)
    
    # Write output
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(output)
    else:
        print(output)


if __name__ == '__main__':
    main()
