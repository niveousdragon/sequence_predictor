# Sequence Prediction Framework

A modular framework for discrete symbol sequence prediction with multiple algorithms, comprehensive testing infrastructure, and evaluation metrics.

## Overview

This framework provides:

- **Abstract base class** (`SequencePredictor`) for implementing sequence prediction algorithms
- **Multiple implementations** from simple baselines to sophisticated methods
- **Comprehensive metrics** (accuracy, perplexity, log-loss, bits-per-symbol)
- **Test sequence generators** with varying difficulty levels
- **Benchmark infrastructure** for comparing methods

## Quick Start

```python
from sequence.methods.ngram import NgramPredictor

# Create and train predictor
predictor = NgramPredictor(n=3, smoothing='laplace')
predictor.fit("ABCABCABCABC")

# Make predictions
next_symbol = predictor.predict_next("AB")  # Returns 'C'
proba_dist = predictor.predict_proba("AB")  # Returns {'A': 0.1, 'B': 0.1, 'C': 0.8}

# Evaluate
metrics = predictor.evaluate("ABCABCABC", min_context=2)
print(metrics['accuracy'], metrics['perplexity'])
```

## Project Structure

```
sequence/
├── __init__.py              # Package initialization
├── base.py                  # Abstract base class SequencePredictor
├── metrics.py               # Evaluation metrics and comparison tools
├── test_sequences.py        # Test sequence generators
├── test_runner.py           # Benchmark infrastructure
├── example_usage.py         # Comprehensive examples
├── methods/                 # Predictor implementations
│   ├── __init__.py
│   ├── simple.py           # Baseline predictors (Uniform, Frequency, LastSymbol)
│   ├── ngram.py            # N-gram predictors with smoothing
│   ├── ppm.py              # PPM (TODO)
│   ├── ctw.py              # CTW (TODO)
│   └── neural.py           # LSTM, Transformer (TODO)
└── README.md               # This file
```

## Implemented Predictors

### Baseline Predictors (sequence/methods/simple.py)

- **UniformPredictor**: Assigns equal probability to all symbols (worst baseline)
- **FrequencyPredictor**: Predicts based on overall symbol frequencies (0-gram)
- **LastSymbolPredictor**: Always predicts the last seen symbol

### N-gram Predictors (sequence/methods/ngram.py)

- **NgramPredictor**: Fixed-order n-gram with Laplace/add-k smoothing
- **VariableOrderNgramPredictor**: Variable-order with backoff strategy

### TODO Predictors (placeholders created)

- **PPMPredictor**: Prediction by Partial Matching
- **CTWPredictor**: Context Tree Weighting
- **LSTMPredictor**: Neural network (requires PyTorch/TensorFlow)
- **TransformerPredictor**: Attention-based (requires PyTorch/TensorFlow)

## Base Class API

All predictors inherit from `SequencePredictor` and must implement:

### Required Methods

```python
def _fit_impl(self, sequence):
    """Learn from training sequence."""
    pass

def _predict_proba_impl(self, context):
    """Return probability distribution over next symbols."""
    pass
```

### Provided Methods

```python
predictor.fit(sequence)                          # Train on sequence
predictor.predict_next(context)                  # Predict most likely symbol
predictor.predict_proba(context)                 # Get probability distribution
predictor.predict_sequence(context, length)      # Generate sequence
predictor.evaluate(test_sequence, min_context)   # Compute metrics
```

## Test Sequences

### Test Levels

The framework includes 7 difficulty levels:

1. **Level 1**: Simple periodic patterns (ABC repeating, alternating)
2. **Level 2**: Context-dependent (runs, interleaved patterns)
3. **Level 3**: Hierarchical (Fibonacci-like, nested)
4. **Level 4**: Long-range dependencies (gaps of 50+ symbols)
5. **Level 5**: Probabilistic (Markov chains, bursty patterns)
6. **Level 6**: Noisy (patterns with random noise)
7. **Level 7**: Adversarial (truly random, large alphabet)

### Generating Custom Sequences

```python
from sequence.test_sequences import TestSequenceGenerator

# Simple patterns
seq1 = TestSequenceGenerator.repeating_pattern("ABC", 10)
seq2 = TestSequenceGenerator.alternating("AB", 20)

# Complex patterns
transition_probs = {'A': {'A': 0.7, 'B': 0.3}, 'B': {'A': 0.9, 'B': 0.1}}
seq3 = TestSequenceGenerator.markov_chain(transition_probs, 'A', 100)

# Long-range dependencies
seq4 = TestSequenceGenerator.long_range_dependency("A", "X", "BC", gap_length=50, num_pairs=10)
```

## Evaluation Metrics

### Available Metrics

- **Accuracy**: Fraction of correctly predicted symbols
- **Perplexity**: Exp of average negative log-probability (lower is better)
- **Log Loss**: Average negative log-probability
- **Bits per Symbol**: Log loss in base 2 (compression perspective)

### Comparison Tools

```python
from sequence.metrics import compare_predictors, cross_validate

# Compare multiple predictors
predictors = [NgramPredictor(n=2), NgramPredictor(n=3)]
results = compare_predictors(predictors, train_seq, test_seq)

# Cross-validation
cv_results = cross_validate(NgramPredictor, sequence, n_folds=5, n=3)
```

## Benchmarking

### Quick Test

```python
from sequence.test_runner import quick_test

predictor = NgramPredictor(n=3)
quick_test(predictor)  # Tests on Level 1-2 sequences
```

### Full Benchmark

```python
from sequence.test_runner import TestRunner
from sequence.test_sequences import TestSuite

runner = TestRunner(train_ratio=0.7, min_context=2)
predictors = [NgramPredictor(n=2), NgramPredictor(n=3)]
test_sequences = TestSuite.get_all()

results = runner.run_benchmark(predictors, test_sequences)
print(runner.generate_report())
runner.save_report("benchmark_results.txt")
```

## Running Examples

```bash
python -m sequence.example_usage
```

This runs 6 comprehensive examples demonstrating:
1. Basic usage of a single predictor
2. Comparing multiple predictors
3. Quick testing on standard sequences
4. Creating custom sequences
5. Interactive prediction demo
6. Full benchmark (optional, slower)

## Creating a New Predictor

```python
from sequence.base import SequencePredictor

class MyPredictor(SequencePredictor):
    def __init__(self, my_param=10):
        super().__init__()
        self.my_param = my_param
        # Initialize your data structures

    def _fit_impl(self, sequence):
        # Learn from training sequence
        # Access: self.alphabet, self.alphabet_size, self.symbol_to_idx
        pass

    def _predict_proba_impl(self, context):
        # Return dict mapping symbols to probabilities
        # Must sum to 1.0
        return {symbol: prob for symbol in self.alphabet}
```

## Design Philosophy

### Why this architecture?

1. **Separation of concerns**: Base class handles common logic (alphabet extraction, evaluation), subclasses focus on algorithm
2. **Consistent interface**: All predictors use same API for training, prediction, evaluation
3. **Easy comparison**: Run multiple algorithms on same benchmarks with minimal code
4. **Extensibility**: Add new predictors by implementing just 2 methods
5. **Testability**: Comprehensive test suite with varying difficulty levels

### Key Design Decisions

- **Sequences as strings or lists**: Both supported uniformly
- **Probability-based predictions**: All methods return distributions, not just point predictions
- **Context limiting**: Built into base class (max_context_length parameter)
- **Evaluation separation**: Metrics computed separately from prediction logic
- **Train/test splitting**: Handled by test runner, not individual predictors

## Performance Expectations

### On Simple Patterns (Level 1-2)

- **Bigram/Trigram**: Should achieve 90-100% accuracy
- **Variable-order**: Should match or exceed fixed n-grams
- **Frequency predictor**: ~33% on ternary alphabet, ~50% on binary

### On Complex Patterns (Level 4-5)

- **N-grams**: Performance degrades with long-range dependencies
- **Variable-order**: Better than fixed n-grams
- **All methods**: Struggle with non-Markovian patterns

### On Random Sequences (Level 7)

- **Perplexity**: Should approach alphabet size
- **Accuracy**: Should approach 1/alphabet_size
- **No method should significantly beat uniform predictor**

## Further Reading

See `../theory/sequence_prediction_methods_comparison.md` for:
- Detailed comparison of algorithms
- Complexity analysis
- When to use each method
- Implementation considerations

## Contributing

To add a new predictor:

1. Create class inheriting from `SequencePredictor`
2. Implement `_fit_impl()` and `_predict_proba_impl()`
3. Add to appropriate file in `methods/`
4. Add import to `methods/__init__.py`
5. Test with `quick_test()` and benchmark suite
6. Update this README

## License

[Your License Here]

## References

For theoretical background on methods, see:
- Cleary & Witten (1984): PPM algorithm
- Willems et al. (1995): Context Tree Weighting
- Chen & Goodman (1999): Empirical study of smoothing techniques
