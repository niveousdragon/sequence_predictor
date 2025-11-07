"""
Example usage of the sequence prediction framework.

This script demonstrates:
1. Basic predictor usage
2. Comparing multiple predictors
3. Running benchmarks
4. Generating custom test sequences
"""

import sys
from sequence.base import SequencePredictor
from sequence.methods.ngram import NgramPredictor, VariableOrderNgramPredictor
from sequence.methods.simple import UniformPredictor, FrequencyPredictor, LastSymbolPredictor
from sequence.test_sequences import TestSequenceGenerator, TestSuite
from sequence.test_runner import TestRunner, quick_test
from sequence.metrics import compare_predictors


def example_1_basic_usage():
    """Example 1: Basic usage of a single predictor."""
    print("\n" + "="*80)
    print("EXAMPLE 1: Basic Predictor Usage")
    print("="*80)

    # Create a simple test sequence
    sequence = "ABCABCABCABCABC" * 10  # Repeating pattern

    # Split into train and test
    train_seq = sequence[:100]
    test_seq = sequence[100:]

    # Create and train a predictor
    predictor = NgramPredictor(n=3, smoothing='laplace', k=1.0)
    predictor.fit(train_seq)

    print(f"\nPredictor: {predictor}")
    print(f"Trained on {len(train_seq)} symbols")
    print(f"Alphabet: {sorted(predictor.alphabet)}")
    print(f"Alphabet size: {predictor.alphabet_size}")

    # Make predictions
    context = "AB"
    next_symbol = predictor.predict_next(context)
    proba_dist = predictor.predict_proba(context)

    print(f"\nGiven context '{context}':")
    print(f"  Predicted next symbol: {next_symbol}")
    print(f"  Probability distribution:")
    for symbol, prob in sorted(proba_dist.items()):
        print(f"    {symbol}: {prob:.4f}")

    # Evaluate on test sequence
    print(f"\nEvaluating on {len(test_seq)} test symbols...")
    metrics = predictor.evaluate(test_seq, min_context=2)

    print(f"  Accuracy:        {metrics['accuracy']:.4f}")
    print(f"  Perplexity:      {metrics['perplexity']:.4f}")
    print(f"  Bits per symbol: {metrics['bits_per_symbol']:.4f}")


def example_2_compare_predictors():
    """Example 2: Compare multiple predictors."""
    print("\n" + "="*80)
    print("EXAMPLE 2: Comparing Multiple Predictors")
    print("="*80)

    # Create test sequence with clear pattern
    sequence = "AABBAABBAABB" * 20  # Context-dependent pattern

    train_seq = sequence[:150]
    test_seq = sequence[150:]

    print(f"\nSequence pattern: runs of 2 (AABBAABB...)")
    print(f"Train length: {len(train_seq)}, Test length: {len(test_seq)}")

    # Create multiple predictors
    predictors = [
        UniformPredictor(),
        FrequencyPredictor(),
        LastSymbolPredictor(),
        NgramPredictor(n=2, smoothing='laplace'),
        NgramPredictor(n=3, smoothing='laplace'),
        VariableOrderNgramPredictor(max_n=5),
    ]

    # Compare them
    results = compare_predictors(predictors, train_seq, test_seq, min_context=2)

    print("\nKey observations:")
    print("  - UniformPredictor should perform worst (random guessing)")
    print("  - FrequencyPredictor ignores context (only uses overall frequencies)")
    print("  - LastSymbolPredictor fails because pattern alternates")
    print("  - Bigram (n=2) should capture the pattern well")
    print("  - Higher-order models might overfit on this small dataset")


def example_3_quick_test():
    """Example 3: Quick test on standard sequences."""
    print("\n" + "="*80)
    print("EXAMPLE 3: Quick Test on Standard Sequences")
    print("="*80)

    # Test a single predictor on simple sequences
    predictor = NgramPredictor(n=3, smoothing='laplace', k=0.5)

    print("\nTesting trigram predictor on Level 1 and 2 sequences...")
    quick_test(predictor, verbose=True)


def example_4_full_benchmark():
    """Example 4: Full benchmark on all test sequences."""
    print("\n" + "="*80)
    print("EXAMPLE 4: Full Benchmark (WARNING: This may take a while!)")
    print("="*80)

    # Create predictors to compare
    predictors = [
        FrequencyPredictor(),
        NgramPredictor(n=2, smoothing='laplace', k=1.0),
        NgramPredictor(n=3, smoothing='laplace', k=0.5),
        VariableOrderNgramPredictor(max_n=4, k=0.1),
    ]

    # Run benchmark
    runner = TestRunner(train_ratio=0.7, min_context=2)

    # Use subset of tests for demo
    test_seqs = {}
    test_seqs.update(TestSuite.level_1_simple())
    test_seqs.update(TestSuite.level_2_context_dependent())
    test_seqs.update(TestSuite.level_5_probabilistic())

    results = runner.run_benchmark(predictors, test_seqs, verbose=True)

    # Generate and print report
    print(runner.generate_report())

    # Find best predictor per test
    print("\n\nBest predictor for each test (by accuracy):")
    best = runner.get_best_predictor_per_test(metric='accuracy')
    for test_name, pred_name in sorted(best.items()):
        print(f"  {test_name:30s} -> {pred_name}")


def example_5_custom_sequences():
    """Example 5: Creating custom test sequences."""
    print("\n" + "="*80)
    print("EXAMPLE 5: Custom Test Sequences")
    print("="*80)

    # Generate various custom sequences
    print("\n1. Simple repeating pattern:")
    seq1 = TestSequenceGenerator.repeating_pattern("ABC", 5)
    print(f"   {seq1}")

    print("\n2. Alternating:")
    seq2 = TestSequenceGenerator.alternating("XY", 20)
    print(f"   {seq2}")

    print("\n3. Fibonacci-like:")
    seq3 = TestSequenceGenerator.fibonacci_symbols("AB", 5)
    print(f"   {seq3}")

    print("\n4. Markov chain (biased):")
    transition_probs = {
        'A': {'A': 0.8, 'B': 0.2},  # A tends to stay A
        'B': {'A': 0.5, 'B': 0.5}   # B is neutral
    }
    seq4 = TestSequenceGenerator.markov_chain(transition_probs, 'A', 50, seed=42)
    print(f"   {''.join(seq4)}")

    print("\n5. Long-range dependency:")
    seq5 = TestSequenceGenerator.long_range_dependency("A", "X", "BC", 10, 5)
    print(f"   {seq5}")
    print("   (Pattern: 'A' is followed by 'X' after 10 symbols)")

    # Test a predictor on custom sequence
    print("\n\nTesting trigram predictor on Fibonacci sequence:")
    predictor = NgramPredictor(n=3, smoothing='laplace')
    train = seq3[:len(seq3)//2]
    test = seq3[len(seq3)//2:]

    if len(test) > 3:
        predictor.fit(train)
        metrics = predictor.evaluate(test, min_context=2)
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Perplexity: {metrics['perplexity']:.4f}")
    else:
        print("  (Sequence too short for evaluation)")


def example_6_interactive():
    """Example 6: Interactive prediction demo."""
    print("\n" + "="*80)
    print("EXAMPLE 6: Interactive Prediction")
    print("="*80)

    # Train on a simple sequence
    training_data = "ABCABCABC" * 20
    predictor = NgramPredictor(n=3, smoothing='laplace')
    predictor.fit(training_data)

    print(f"\nTrained on: '{training_data[:30]}...'")
    print(f"Alphabet: {sorted(predictor.alphabet)}")

    # Interactive prediction
    test_contexts = ["A", "AB", "ABC", "BC", "CA", "XY"]

    print("\nPredictions for various contexts:")
    for context in test_contexts:
        try:
            next_sym = predictor.predict_next(context)
            proba = predictor.predict_proba(context)
            top_prob = proba.get(next_sym, 0.0)

            print(f"\n  Context: '{context}'")
            print(f"    Prediction: '{next_sym}' (prob: {top_prob:.4f})")
            print(f"    Full distribution: {', '.join(f'{s}:{p:.3f}' for s, p in sorted(proba.items()))}")
        except Exception as e:
            print(f"\n  Context: '{context}'")
            print(f"    Error: {e}")


def main():
    """Run all examples."""
    print("\n" + "#"*80)
    print("#" + " "*78 + "#")
    print("#" + "  SEQUENCE PREDICTION FRAMEWORK - EXAMPLE USAGE".center(78) + "#")
    print("#" + " "*78 + "#")
    print("#"*80)

    examples = [
        ("Basic Usage", example_1_basic_usage),
        ("Comparing Predictors", example_2_compare_predictors),
        ("Quick Test", example_3_quick_test),
        ("Custom Sequences", example_5_custom_sequences),
        ("Interactive Demo", example_6_interactive),
        # Uncomment for full benchmark (slower):
        # ("Full Benchmark", example_4_full_benchmark),
    ]

    for name, example_func in examples:
        try:
            example_func()
            input("\n[Press Enter to continue to next example...]")
        except KeyboardInterrupt:
            print("\n\nExamples interrupted by user.")
            break
        except Exception as e:
            print(f"\n\nERROR in {name}: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "#"*80)
    print("#" + "  END OF EXAMPLES".center(78) + "#")
    print("#"*80)
    print("\nFor more information, see:")
    print("  - theory/sequence_prediction_methods_comparison.md")
    print("  - sequence/base.py (base class)")
    print("  - sequence/methods/ (predictor implementations)")
    print("  - sequence/test_sequences.py (test generators)")


if __name__ == "__main__":
    main()
