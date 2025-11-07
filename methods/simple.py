"""
Simple baseline predictors for comparison.
"""

from collections import Counter
from typing import Union, List, Any, Dict
import sys
sys.path.append('..')

from ..base import SequencePredictor


class UniformPredictor(SequencePredictor):
    """
    Baseline predictor that assigns uniform probability to all symbols.

    This is the worst reasonable predictor - useful as a baseline.
    Expected perplexity = alphabet size.
    """

    def __init__(self):
        super().__init__()

    def _fit_impl(self, sequence: Union[str, List[Any]]) -> None:
        """
        No learning needed - just remember the alphabet.

        Args:
            sequence: Training sequence (only used for alphabet)
        """
        # Alphabet already extracted by base class
        pass

    def _predict_proba_impl(self, context: Union[str, List[Any]]) -> Dict[Any, float]:
        """
        Return uniform distribution over alphabet.

        Args:
            context: Ignored

        Returns:
            Uniform probability distribution
        """
        prob = 1.0 / self.alphabet_size
        return {symbol: prob for symbol in self.alphabet}

    def __repr__(self) -> str:
        return f"UniformPredictor(alphabet_size={self.alphabet_size})"


class FrequencyPredictor(SequencePredictor):
    """
    Predictor based only on symbol frequencies (0-gram model).

    Ignores all context, always predicts based on overall frequency.
    Better baseline than uniform, worse than bigram.
    """

    def __init__(self):
        super().__init__()
        self.symbol_counts = Counter()
        self.total_count = 0

    def _fit_impl(self, sequence: Union[str, List[Any]]) -> None:
        """
        Count symbol frequencies.

        Args:
            sequence: Training sequence
        """
        self.symbol_counts = Counter(sequence)
        self.total_count = len(sequence)

    def _predict_proba_impl(self, context: Union[str, List[Any]]) -> Dict[Any, float]:
        """
        Return probability based on overall frequencies.

        Args:
            context: Ignored

        Returns:
            Probability distribution based on frequencies
        """
        probabilities = {}
        for symbol in self.alphabet:
            count = self.symbol_counts.get(symbol, 0)
            probabilities[symbol] = count / self.total_count if self.total_count > 0 else 0.0

        return probabilities

    def __repr__(self) -> str:
        return f"FrequencyPredictor(total_count={self.total_count})"


class LastSymbolPredictor(SequencePredictor):
    """
    Trivial predictor: always predict the last seen symbol.

    Good for testing and for sequences with strong local repetition.
    """

    def __init__(self):
        super().__init__()

    def _fit_impl(self, sequence: Union[str, List[Any]]) -> None:
        """
        No learning needed.

        Args:
            sequence: Training sequence (only used for alphabet)
        """
        pass

    def _predict_proba_impl(self, context: Union[str, List[Any]]) -> Dict[Any, float]:
        """
        Assign probability 1 to last symbol, 0 to others.

        Args:
            context: Previous symbols

        Returns:
            Deterministic distribution (1 for last symbol, 0 for others)
        """
        if len(context) == 0:
            # No context - return uniform
            prob = 1.0 / self.alphabet_size
            return {symbol: prob for symbol in self.alphabet}

        # Get last symbol
        last_symbol = context[-1]

        # Deterministic prediction
        probabilities = {symbol: 0.0 for symbol in self.alphabet}
        if last_symbol in self.alphabet:
            probabilities[last_symbol] = 1.0
        else:
            # If last symbol not in alphabet, uniform
            prob = 1.0 / self.alphabet_size
            probabilities = {symbol: prob for symbol in self.alphabet}

        return probabilities

    def __repr__(self) -> str:
        return "LastSymbolPredictor()"
