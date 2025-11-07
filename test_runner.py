"""
Test runner for evaluating sequence predictors on benchmark sequences.
"""

from typing import List, Dict, Any
import time
from .base import SequencePredictor
from .test_sequences import TestSuite


class TestRunner:
    """
    Runs multiple predictors on multiple test sequences and generates reports.
    """

    def __init__(self, train_ratio: float = 0.7, min_context: int = 1):
        """
        Initialize test runner.

        Args:
            train_ratio: Fraction of sequence to use for training (rest for testing)
            min_context: Minimum context length before starting evaluation
        """
        self.train_ratio = train_ratio
        self.min_context = min_context
        self.results = {}

    def run_single_test(self,
                       predictor: SequencePredictor,
                       sequence: str,
                       test_name: str = "test") -> Dict[str, Any]:
        """
        Run a single predictor on a single sequence.

        Args:
            predictor: Sequence predictor instance
            sequence: Full test sequence
            test_name: Name of the test

        Returns:
            Dictionary with results including timing information
        """
        # Split into train/test
        split_point = int(len(sequence) * self.train_ratio)
        train_seq = sequence[:split_point]
        test_seq = sequence[split_point:]

        # Training
        train_start = time.time()
        predictor.fit(train_seq)
        train_time = time.time() - train_start

        # Testing
        test_start = time.time()
        metrics = predictor.evaluate(test_seq, min_context=self.min_context)
        test_time = time.time() - test_start

        # Combine results
        results = {
            'test_name': test_name,
            'predictor': predictor.__class__.__name__,
            'train_length': len(train_seq),
            'test_length': len(test_seq),
            'alphabet_size': predictor.alphabet_size,
            'train_time': train_time,
            'test_time': test_time,
            **metrics
        }

        return results

    def run_benchmark(self,
                     predictors: List[SequencePredictor],
                     test_sequences: Dict[str, str] = None,
                     verbose: bool = True) -> Dict[str, List[Dict]]:
        """
        Run benchmark of multiple predictors on multiple sequences.

        Args:
            predictors: List of predictor instances
            test_sequences: Dict of test_name -> sequence. If None, uses default suite.
            verbose: Print progress

        Returns:
            Dictionary mapping test names to lists of results (one per predictor)
        """
        if test_sequences is None:
            test_sequences = TestSuite.get_all()

        results = {test_name: [] for test_name in test_sequences}

        total_tests = len(predictors) * len(test_sequences)
        current_test = 0

        if verbose:
            print("\n" + "="*80)
            print("BENCHMARK: Running {} predictors on {} test sequences".format(
                len(predictors), len(test_sequences)
            ))
            print("="*80)

        for test_name, sequence in test_sequences.items():
            if verbose:
                print(f"\n[{test_name}] - Length: {len(sequence)}, "
                      f"Alphabet: {len(set(sequence))}")

            for predictor in predictors:
                current_test += 1

                try:
                    # Create fresh predictor instance to avoid state issues
                    predictor_copy = predictor.__class__(**predictor.__dict__)

                    result = self.run_single_test(predictor_copy, sequence, test_name)
                    results[test_name].append(result)

                    if verbose:
                        print(f"  [{current_test}/{total_tests}] {result['predictor']:30s} "
                              f"Acc: {result['accuracy']:.3f}  "
                              f"Perp: {result['perplexity']:7.2f}  "
                              f"Time: {result['train_time']+result['test_time']:.3f}s")

                except Exception as e:
                    if verbose:
                        print(f"  [{current_test}/{total_tests}] {predictor.__class__.__name__:30s} "
                              f"FAILED: {str(e)}")
                    results[test_name].append({
                        'test_name': test_name,
                        'predictor': predictor.__class__.__name__,
                        'error': str(e)
                    })

        if verbose:
            print("\n" + "="*80)
            print("BENCHMARK COMPLETE")
            print("="*80)

        self.results = results
        return results

    def generate_report(self, results: Dict[str, List[Dict]] = None) -> str:
        """
        Generate human-readable report from benchmark results.

        Args:
            results: Results from run_benchmark(). If None, uses self.results.

        Returns:
            Formatted report string
        """
        if results is None:
            results = self.results

        if not results:
            return "No results available. Run benchmark first."

        report = []
        report.append("\n" + "="*80)
        report.append("BENCHMARK REPORT")
        report.append("="*80)

        # Summary by predictor
        predictor_scores = {}
        for test_name, test_results in results.items():
            for result in test_results:
                if 'error' in result:
                    continue

                pred_name = result['predictor']
                if pred_name not in predictor_scores:
                    predictor_scores[pred_name] = {
                        'accuracies': [],
                        'perplexities': [],
                        'times': []
                    }

                predictor_scores[pred_name]['accuracies'].append(result['accuracy'])
                predictor_scores[pred_name]['perplexities'].append(result['perplexity'])
                predictor_scores[pred_name]['times'].append(
                    result['train_time'] + result['test_time']
                )

        # Overall summary
        report.append("\nOVERALL SUMMARY (averaged across all tests):")
        report.append("-" * 80)
        report.append(f"{'Predictor':<30} {'Avg Accuracy':>12} {'Avg Perplexity':>15} {'Avg Time (s)':>12}")
        report.append("-" * 80)

        for pred_name, scores in sorted(predictor_scores.items()):
            avg_acc = sum(scores['accuracies']) / len(scores['accuracies'])
            avg_perp = sum(scores['perplexities']) / len(scores['perplexities'])
            avg_time = sum(scores['times']) / len(scores['times'])

            report.append(f"{pred_name:<30} {avg_acc:>12.4f} {avg_perp:>15.2f} {avg_time:>12.3f}")

        # Detailed results by test
        report.append("\n\nDETAILED RESULTS BY TEST:")
        report.append("="*80)

        for test_name, test_results in sorted(results.items()):
            report.append(f"\n{test_name}:")
            report.append("-" * 80)
            report.append(f"{'Predictor':<30} {'Accuracy':>10} {'Perplexity':>12} {'Bits/Sym':>10} {'Time':>8}")
            report.append("-" * 80)

            for result in test_results:
                if 'error' in result:
                    report.append(f"{result['predictor']:<30} ERROR: {result['error']}")
                else:
                    report.append(
                        f"{result['predictor']:<30} "
                        f"{result['accuracy']:>10.4f} "
                        f"{result['perplexity']:>12.2f} "
                        f"{result['bits_per_symbol']:>10.3f} "
                        f"{result['train_time']+result['test_time']:>8.3f}s"
                    )

        report.append("\n" + "="*80)

        return '\n'.join(report)

    def save_report(self, filename: str, results: Dict[str, List[Dict]] = None):
        """
        Save report to file.

        Args:
            filename: Output filename
            results: Results to save (if None, uses self.results)
        """
        report = self.generate_report(results)

        with open(filename, 'w') as f:
            f.write(report)

        print(f"\nReport saved to: {filename}")

    def get_best_predictor_per_test(self,
                                    metric: str = 'accuracy',
                                    results: Dict[str, List[Dict]] = None) -> Dict[str, str]:
        """
        Find best predictor for each test based on a metric.

        Args:
            metric: Metric to optimize ('accuracy', 'perplexity', 'bits_per_symbol')
            results: Results to analyze (if None, uses self.results)

        Returns:
            Dictionary mapping test names to best predictor names
        """
        if results is None:
            results = self.results

        best_predictors = {}

        for test_name, test_results in results.items():
            valid_results = [r for r in test_results if 'error' not in r]

            if not valid_results:
                best_predictors[test_name] = "None (all failed)"
                continue

            if metric == 'perplexity' or metric == 'bits_per_symbol':
                # Lower is better
                best = min(valid_results, key=lambda x: x[metric])
            else:
                # Higher is better (accuracy)
                best = max(valid_results, key=lambda x: x[metric])

            best_predictors[test_name] = best['predictor']

        return best_predictors


def quick_test(predictor: SequencePredictor, verbose: bool = True):
    """
    Quick test of a predictor on a few simple sequences.

    Args:
        predictor: Predictor to test
        verbose: Print results
    """
    runner = TestRunner(train_ratio=0.7, min_context=1)

    # Use only level 1 and 2 tests for quick testing
    test_seqs = {}
    test_seqs.update(TestSuite.level_1_simple())
    test_seqs.update(TestSuite.level_2_context_dependent())

    results = runner.run_benchmark([predictor], test_seqs, verbose=verbose)

    if verbose:
        print(runner.generate_report(results))

    return results
