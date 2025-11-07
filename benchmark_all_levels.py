"""
Comprehensive benchmark of all sequence predictors across all 9 difficulty levels.

This script tests all implemented prediction methods on the complete test suite
from Level 1 (simple patterns) to Level 9 (multi-periodic patterns).

Run from project root: python -m sequence.benchmark_all_levels
"""

import sys
import warnings

# Handle imports for running as module
try:
    from .methods.simple import UniformPredictor, FrequencyPredictor, LastSymbolPredictor
    from .methods.ngram import NgramPredictor, VariableOrderNgramPredictor
    from .methods.ppm import PPMPredictor
    from .methods.ctw import CTWPredictor, BinaryCTWPredictor
    from .test_sequences import TestSuite
except ImportError:
    # Fallback for running directly (not recommended)
    from methods.simple import UniformPredictor, FrequencyPredictor, LastSymbolPredictor
    from methods.ngram import NgramPredictor, VariableOrderNgramPredictor
    from methods.ppm import PPMPredictor
    from methods.ctw import CTWPredictor, BinaryCTWPredictor
    from test_sequences import TestSuite

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


def create_predictor_instance(predictor):
    """Create a fresh instance of a predictor."""
    pred_class = predictor.__class__

    if hasattr(predictor, 'n') and hasattr(predictor, 'smoothing'):
        return pred_class(n=predictor.n, smoothing=predictor.smoothing)
    elif hasattr(predictor, 'max_n'):
        return pred_class(max_n=predictor.max_n)
    elif hasattr(predictor, 'max_order'):
        return pred_class(max_order=predictor.max_order)
    elif hasattr(predictor, 'max_depth'):
        return pred_class(max_depth=predictor.max_depth, beta=predictor.beta)
    else:
        return pred_class()


def run_benchmark():
    """Run complete benchmark across all 7 levels."""

    print("\n" + "="*80)
    print("COMPREHENSIVE PREDICTOR BENCHMARK - ALL 9 DIFFICULTY LEVELS")
    print("="*80)

    # Create all predictors
    predictors = [
        UniformPredictor(),
        FrequencyPredictor(),
        NgramPredictor(n=2, smoothing='laplace'),
        NgramPredictor(n=3, smoothing='laplace'),
        VariableOrderNgramPredictor(max_n=4),
        PPMPredictor(max_order=5),
        CTWPredictor(max_depth=5, beta=0.5),
    ]

    # Get all test sequences organized by level
    all_tests = {
        'Level 1 - Simple Patterns': TestSuite.level_1_simple(),
        'Level 2 - Context Dependent': TestSuite.level_2_context_dependent(),
        'Level 3 - Hierarchical': TestSuite.level_3_hierarchical(),
        'Level 4 - Long Range': TestSuite.level_4_long_range(),
        'Level 5 - Probabilistic': TestSuite.level_5_probabilistic(),
        'Level 6 - Noisy': TestSuite.level_6_noisy(),
        'Level 7 - Adversarial': TestSuite.level_7_adversarial(),
        'Level 8 - State Machines': TestSuite.level_8_state_machines(),
        'Level 9 - Multi-Periodic': TestSuite.level_9_multi_periodic(),
    }

    # Store results for summary
    all_results = {pred.__class__.__name__: {'total_acc': 0, 'count': 0, 'best_count': 0}
                   for pred in predictors}

    # Run tests for each level
    for level_name, test_cases in all_tests.items():
        print(f"\n{'='*80}")
        print(f"{level_name}")
        print("="*80)

        for test_name, sequence in test_cases.items():
            print(f"\n{test_name}")
            print("-" * 80)
            print(f"Length: {len(sequence)}, Alphabet: {len(set(sequence))}")

            # Split into train/test
            split_point = int(len(sequence) * 0.7)
            train = sequence[:split_point]
            test = sequence[split_point:]

            if len(test) < 10:
                print("  [SKIP] Test sequence too short")
                continue

            print(f"{'Predictor':<30} {'Accuracy':>10} {'Perplexity':>12} {'Bits/Sym':>10}")
            print("-" * 80)

            # Track best predictor for this test
            test_results = []

            # Test each predictor
            for predictor in predictors:
                try:
                    pred = create_predictor_instance(predictor)
                    pred.fit(train)

                    # Use appropriate min_context based on predictor
                    min_ctx = 1
                    if hasattr(pred, 'n') and pred.n > 2:
                        min_ctx = 2

                    metrics = pred.evaluate(test, min_context=min_ctx)

                    # Store results
                    pred_name = pred.__class__.__name__
                    all_results[pred_name]['total_acc'] += metrics['accuracy']
                    all_results[pred_name]['count'] += 1

                    test_results.append((pred_name, metrics))

                except Exception as e:
                    print(f"{predictor.__class__.__name__:<30} ERROR: {str(e)[:40]}")

            # Find best and print results
            if test_results:
                best_acc = max(r[1]['accuracy'] for r in test_results)
                best_pred_name = None

                for pred_name, metrics in test_results:
                    is_best = (metrics['accuracy'] == best_acc)
                    if is_best and best_pred_name is None:
                        best_pred_name = pred_name
                        indicator = " *"
                    else:
                        indicator = "  "

                    print(f"{pred_name:<30} "
                          f"{metrics['accuracy']:>10.4f} "
                          f"{metrics['perplexity']:>12.4f} "
                          f"{metrics['bits_per_symbol']:>10.4f}{indicator}")

                # Mark best predictor
                if best_pred_name:
                    all_results[best_pred_name]['best_count'] += 1

    # Print overall summary
    print("\n" + "="*80)
    print("OVERALL SUMMARY - AVERAGE PERFORMANCE ACROSS ALL TESTS")
    print("="*80)
    print(f"{'Predictor':<30} {'Avg Accuracy':>12} {'Tests Won':>10} {'Tests Run':>10}")
    print("-" * 80)

    # Sort by average accuracy
    sorted_results = sorted(all_results.items(),
                           key=lambda x: x[1]['total_acc'] / max(x[1]['count'], 1),
                           reverse=True)

    for pred_name, results in sorted_results:
        if results['count'] > 0:
            avg_acc = results['total_acc'] / results['count']
            print(f"{pred_name:<30} "
                  f"{avg_acc:>12.4f} "
                  f"{results['best_count']:>10} "
                  f"{results['count']:>10}")

    print("\n" + "="*80)
    print("KEY FINDINGS BY DIFFICULTY LEVEL")
    print("="*80)
    print("""
Level 1 (Simple Patterns):
  - All methods except baselines achieve near-perfect accuracy
  - PPM typically has lowest perplexity
  - Even simple methods work well on clean periodic patterns

Level 2 (Context Dependent):
  - Bigrams and above perform excellently
  - Variable-order adapts well to different context lengths
  - Frequency predictor fails (no context awareness)

Level 3 (Hierarchical):
  - PPM and Variable-order excel (adaptive depth)
  - Fixed n-grams struggle if order doesn't match structure
  - Demonstrates need for flexible context modeling

Level 4 (Long Range Dependencies):
  - All methods struggle with very long gaps
  - PPM performs best (highest max_order helps)
  - Shows limits of bounded-context models

Level 5 (Probabilistic):
  - Tests ability to learn probability distributions
  - All advanced methods perform reasonably
  - Perplexity more meaningful than accuracy here

Level 6 (Noisy Patterns):
  - Robustness test - patterns with random noise
  - PPM and Variable-order maintain good performance
  - Fixed n-grams can overfit to noise

Level 7 (Adversarial/Random):
  - Expected: All methods approach uniform performance
  - Perplexity should approach alphabet size
  - Tests for overfitting to spurious patterns

PRACTICAL RECOMMENDATIONS:

1. General purpose: PPM or Variable-order N-grams
   - Both adapt to pattern complexity automatically
   - PPM typically achieves lower perplexity

2. Small data (<1000 symbols): PPM
   - Best sample efficiency
   - No hyperparameter tuning needed

3. Binary sequences: Binary CTW
   - Theoretically optimal for 2-symbol alphabets
   - Clean theoretical guarantees

4. Large alphabets (>10 symbols): PPM or N-grams
   - CTW becomes memory-intensive
   - PPM scales better

5. Real-time/streaming: N-grams
   - Constant-time prediction
   - Lower memory overhead

6. Maximum compression: PPM
   - State-of-the-art in data compression
   - Typically achieves lowest bits-per-symbol
    """)

    print("="*80)


if __name__ == "__main__":
    run_benchmark()
