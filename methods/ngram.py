"""
N-gram based sequence predictors with various smoothing techniques.
"""

from collections import defaultdict, Counter
from typing import Union, List, Any, Dict
import sys
sys.path.append('..')

from ..base import SequencePredictor


class NgramPredictor(SequencePredictor):
    """
    N-gram predictor with add-k (Laplace) smoothing.

    Uses counts of n-grams to predict next symbol based on previous n-1 symbols.
    Supports different smoothing techniques to handle unseen n-grams.

    Attributes:
        n (int): Order of n-gram (e.g., 3 for trigrams)
        smoothing (str): Smoothing method ('laplace', 'add-k', 'none')
        k (float): Smoothing parameter for add-k smoothing
    """

    def __init__(self, n: int = 3, smoothing: str = 'laplace', k: float = 1.0):
        """
        Initialize N-gram predictor.

        Args:
            n: Order of n-gram (1=unigram, 2=bigram, 3=trigram, etc.)
            smoothing: Smoothing method ('laplace', 'add-k', 'none')
            k: Smoothing constant (k=1.0 for Laplace, k<1.0 for less smoothing)
        """
        if n < 1:
            raise ValueError("n must be at least 1")
        if k < 0:
            raise ValueError("k must be non-negative")

        super().__init__(max_context_length=n-1)
        self.n = n
        self.smoothing = smoothing
        self.k = k

        # Store n-gram counts
        self.ngram_counts = defaultdict(Counter)  # (context) -> {symbol: count}
        self.context_counts = Counter()  # (context) -> total count

    def _fit_impl(self, sequence: Union[str, List[Any]]) -> None:
        """
        Learn n-gram statistics from training sequence.

        Args:
            sequence: Training sequence
        """
        # Convert to list for uniform handling
        if isinstance(sequence, str):
            sequence = list(sequence)

        # Count n-grams
        for i in range(len(sequence)):
            # Get context (previous n-1 symbols)
            start_idx = max(0, i - (self.n - 1))
            context = tuple(sequence[start_idx:i])

            # Current symbol
            symbol = sequence[i]

            # Update counts
            self.ngram_counts[context][symbol] += 1
            self.context_counts[context] += 1

    def _predict_proba_impl(self, context: Union[str, List[Any]]) -> Dict[Any, float]:
        """
        Compute probability distribution over next symbols.

        Args:
            context: Previous symbols

        Returns:
            Dictionary mapping symbols to probabilities
        """
        # Convert to tuple for hashing
        if isinstance(context, str):
            context = list(context)

        # Use last n-1 symbols as context
        context_len = min(len(context), self.n - 1)
        if context_len > 0:
            context_tuple = tuple(context[-context_len:])
        else:
            context_tuple = tuple()

        # Get counts for this context
        symbol_counts = self.ngram_counts[context_tuple]
        total_count = self.context_counts[context_tuple]

        # Compute probabilities with smoothing
        probabilities = {}

        if self.smoothing == 'none':
            # No smoothing - only seen symbols get probability
            if total_count > 0:
                for symbol in symbol_counts:
                    probabilities[symbol] = symbol_counts[symbol] / total_count
            else:
                # Uniform distribution if context never seen
                for symbol in self.alphabet:
                    probabilities[symbol] = 1.0 / self.alphabet_size

        elif self.smoothing in ['laplace', 'add-k']:
            # Add-k smoothing (Laplace when k=1)
            # P(symbol|context) = (count(context, symbol) + k) / (count(context) + k * |V|)
            denominator = total_count + self.k * self.alphabet_size

            for symbol in self.alphabet:
                numerator = symbol_counts[symbol] + self.k
                probabilities[symbol] = numerator / denominator

        else:
            raise ValueError(f"Unknown smoothing method: {self.smoothing}")

        # Normalize to ensure sum is exactly 1.0
        total_prob = sum(probabilities.values())
        if total_prob > 0:
            probabilities = {s: p/total_prob for s, p in probabilities.items()}

        return probabilities

    def get_ngram_counts(self) -> Dict[tuple, Dict[Any, int]]:
        """
        Get the learned n-gram counts.

        Returns:
            Dictionary mapping contexts to symbol counts
        """
        return dict(self.ngram_counts)

    def __repr__(self) -> str:
        fitted_str = "fitted" if self.is_fitted else "not fitted"
        return f"NgramPredictor(n={self.n}, smoothing='{self.smoothing}', k={self.k}, {fitted_str})"


class VariableOrderNgramPredictor(SequencePredictor):
    """
    Variable-order n-gram predictor.

    Tries longest context first, backs off to shorter contexts if not found.
    Similar to PPM but simpler - uses fixed backoff strategy.
    """

    def __init__(self, max_n: int = 5, smoothing: str = 'laplace', k: float = 0.1):
        """
        Initialize variable-order n-gram predictor.

        Args:
            max_n: Maximum order to consider
            smoothing: Smoothing method for each order
            k: Smoothing constant
        """
        super().__init__(max_context_length=max_n-1)
        self.max_n = max_n
        self.smoothing = smoothing
        self.k = k

        # Store predictors of different orders
        self.predictors = []

    def _fit_impl(self, sequence: Union[str, List[Any]]) -> None:
        """
        Learn n-grams of different orders.

        Args:
            sequence: Training sequence
        """
        # Train n-gram models of orders 1 to max_n
        self.predictors = []
        for n in range(1, self.max_n + 1):
            predictor = NgramPredictor(n=n, smoothing=self.smoothing, k=self.k)
            # Set alphabet from parent
            predictor.alphabet = self.alphabet
            predictor.alphabet_size = self.alphabet_size
            predictor.symbol_to_idx = self.symbol_to_idx
            predictor.idx_to_symbol = self.idx_to_symbol
            predictor.is_fitted = True
            predictor._fit_impl(sequence)
            self.predictors.append(predictor)

    def _predict_proba_impl(self, context: Union[str, List[Any]]) -> Dict[Any, float]:
        """
        Predict using variable-order backoff.

        Tries longest context first, backs off to shorter if confidence is low.

        Args:
            context: Previous symbols

        Returns:
            Dictionary mapping symbols to probabilities
        """
        if isinstance(context, str):
            context = list(context)

        # Try from longest to shortest context
        for predictor in reversed(self.predictors):
            order = predictor.n
            context_len = min(len(context), order - 1)

            if context_len >= 0:
                proba = predictor._predict_proba_impl(context[-context_len:] if context_len > 0 else [])

                # Check if we have confident prediction
                # (if we've seen this context before, use it)
                context_tuple = tuple(context[-context_len:]) if context_len > 0 else tuple()
                if context_tuple in predictor.context_counts:
                    return proba

        # Fallback to unigram if nothing found
        return self.predictors[0]._predict_proba_impl([])

    def __repr__(self) -> str:
        fitted_str = "fitted" if self.is_fitted else "not fitted"
        return f"VariableOrderNgramPredictor(max_n={self.max_n}, {fitted_str})"
