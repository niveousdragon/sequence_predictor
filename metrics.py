"""
Evaluation metrics for sequence predictors.
"""

from typing import Dict, List, Union, Any
import numpy as np
from .base import SequencePredictor


def compute_metrics(predictor: SequencePredictor,
                   test_sequence: Union[str, List[Any]],
                   min_context: int = 0) -> Dict[str, float]:
    """
    Compute all evaluation metrics for a predictor on test sequence.

    Args:
        predictor: Fitted sequence predictor
        test_sequence: Test sequence
        min_context: Minimum context before starting evaluation

    Returns:
        Dictionary of metrics
    """
    return predictor.evaluate(test_sequence, min_context=min_context)


def evaluate_predictor(predictor: SequencePredictor,
                       train_sequence: Union[str, List[Any]],
                       test_sequence: Union[str, List[Any]],
                       min_context: int = 0,
                       verbose: bool = True) -> Dict[str, float]:
    """
    Train predictor and evaluate on test sequence.

    Args:
        predictor: Sequence predictor (not yet fitted)
        train_sequence: Training sequence
        test_sequence: Test sequence
        min_context: Minimum context before evaluation
        verbose: Print results

    Returns:
        Dictionary of metrics
    """
    # Train
    predictor.fit(train_sequence)

    # Evaluate
    metrics = predictor.evaluate(test_sequence, min_context=min_context)

    if verbose:
        print(f"\n{predictor.__class__.__name__} Evaluation:")
        print(f"  Accuracy:        {metrics['accuracy']:.4f} ({metrics['n_correct']}/{metrics['n_predictions']})")
        print(f"  Perplexity:      {metrics['perplexity']:.4f}")
        print(f"  Log Loss:        {metrics['log_loss']:.4f}")
        print(f"  Bits per Symbol: {metrics['bits_per_symbol']:.4f}")

    return metrics


def compare_predictors(predictors: List[SequencePredictor],
                      train_sequence: Union[str, List[Any]],
                      test_sequence: Union[str, List[Any]],
                      min_context: int = 0) -> Dict[str, Dict[str, float]]:
    """
    Compare multiple predictors on the same data.

    Args:
        predictors: List of sequence predictors
        train_sequence: Training sequence
        test_sequence: Test sequence
        min_context: Minimum context before evaluation

    Returns:
        Dictionary mapping predictor names to their metrics
    """
    results = {}

    print("\n" + "="*70)
    print("PREDICTOR COMPARISON")
    print("="*70)

    for predictor in predictors:
        name = predictor.__class__.__name__
        metrics = evaluate_predictor(predictor, train_sequence, test_sequence,
                                     min_context=min_context, verbose=False)
        results[name] = metrics

    # Print comparison table
    print("\n{:<30} {:>10} {:>12} {:>10} {:>10}".format(
        "Method", "Accuracy", "Perplexity", "Log Loss", "Bits/Sym"))
    print("-" * 70)

    for name, metrics in results.items():
        print("{:<30} {:>10.4f} {:>12.4f} {:>10.4f} {:>10.4f}".format(
            name,
            metrics['accuracy'],
            metrics['perplexity'],
            metrics['log_loss'],
            metrics['bits_per_symbol']
        ))

    print("="*70)

    return results


def cross_validate(predictor_class,
                   sequence: Union[str, List[Any]],
                   n_folds: int = 5,
                   min_context: int = 0,
                   **predictor_kwargs) -> Dict[str, List[float]]:
    """
    Perform cross-validation on a sequence.

    Note: For sequences, we use block-based CV to preserve temporal order.

    Args:
        predictor_class: Predictor class (not instance)
        sequence: Full sequence
        n_folds: Number of folds
        min_context: Minimum context before evaluation
        **predictor_kwargs: Arguments to pass to predictor constructor

    Returns:
        Dictionary mapping metric names to lists of values (one per fold)
    """
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")

    fold_size = len(sequence) // n_folds
    if fold_size < min_context + 10:
        raise ValueError("Sequence too short for cross-validation with given parameters")

    all_metrics = {
        'accuracy': [],
        'perplexity': [],
        'log_loss': [],
        'bits_per_symbol': []
    }

    print(f"\nPerforming {n_folds}-fold cross-validation...")

    for fold in range(n_folds):
        # Create test split (one fold)
        test_start = fold * fold_size
        test_end = test_start + fold_size if fold < n_folds - 1 else len(sequence)

        # Create train split (all other folds)
        train_sequence = sequence[:test_start] + sequence[test_end:]
        test_sequence = sequence[test_start:test_end]

        if len(train_sequence) < 10 or len(test_sequence) < min_context + 1:
            print(f"  Fold {fold+1}: Skipping (insufficient data)")
            continue

        # Train and evaluate
        predictor = predictor_class(**predictor_kwargs)
        predictor.fit(train_sequence)
        metrics = predictor.evaluate(test_sequence, min_context=min_context)

        # Store metrics
        for key in all_metrics:
            all_metrics[key].append(metrics[key])

        print(f"  Fold {fold+1}/{n_folds}: Accuracy={metrics['accuracy']:.4f}, "
              f"Perplexity={metrics['perplexity']:.4f}")

    # Print summary
    print("\nCross-Validation Results:")
    for metric_name in ['accuracy', 'perplexity', 'log_loss', 'bits_per_symbol']:
        values = all_metrics[metric_name]
        if values:
            mean_val = np.mean(values)
            std_val = np.std(values)
            print(f"  {metric_name:20s}: {mean_val:.4f} ± {std_val:.4f}")

    return all_metrics


def compute_confusion_matrix(predictor: SequencePredictor,
                            test_sequence: Union[str, List[Any]],
                            min_context: int = 0) -> np.ndarray:
    """
    Compute confusion matrix for predictions.

    Args:
        predictor: Fitted predictor
        test_sequence: Test sequence
        min_context: Minimum context before evaluation

    Returns:
        Confusion matrix (rows=true, cols=predicted)
    """
    if not predictor.is_fitted:
        raise RuntimeError("Predictor must be fitted")

    alphabet_list = sorted(predictor.alphabet)
    n_symbols = len(alphabet_list)
    confusion = np.zeros((n_symbols, n_symbols), dtype=int)

    symbol_to_idx = {s: i for i, s in enumerate(alphabet_list)}

    for i in range(min_context, len(test_sequence)):
        context = test_sequence[:i]
        true_symbol = test_sequence[i]
        predicted_symbol = predictor.predict_next(context)

        if true_symbol in symbol_to_idx and predicted_symbol in symbol_to_idx:
            true_idx = symbol_to_idx[true_symbol]
            pred_idx = symbol_to_idx[predicted_symbol]
            confusion[true_idx, pred_idx] += 1

    return confusion
