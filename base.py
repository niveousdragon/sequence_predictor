"""
Base class for sequence predictors.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union, Tuple
from collections import Counter
import numpy as np


class SequencePredictor(ABC):
    """
    Abstract base class for all sequence prediction algorithms.

    All sequence predictors should inherit from this class and implement
    the abstract methods: _fit_impl and _predict_proba_impl.

    Attributes:
        alphabet (set): Set of all symbols seen during training
        alphabet_size (int): Number of distinct symbols
        symbol_to_idx (dict): Mapping from symbols to indices
        idx_to_symbol (dict): Mapping from indices to symbols
        is_fitted (bool): Whether the model has been trained
    """

    def __init__(self, max_context_length: Optional[int] = None):
        """
        Initialize the sequence predictor.

        Args:
            max_context_length: Maximum length of context to consider.
                              None means no limit (use full history).
        """
        self.max_context_length = max_context_length
        self.alphabet = set()
        self.alphabet_size = 0
        self.symbol_to_idx = {}
        self.idx_to_symbol = {}
        self.is_fitted = False

    def fit(self, sequence: Union[str, List[Any]]) -> 'SequencePredictor':
        """
        Train the predictor on a sequence.

        Args:
            sequence: Training sequence (string or list of symbols)

        Returns:
            self for method chaining
        """
        if len(sequence) == 0:
            raise ValueError("Cannot fit on empty sequence")

        # Extract alphabet
        self.alphabet = set(sequence)
        self.alphabet_size = len(self.alphabet)
        self.symbol_to_idx = {s: i for i, s in enumerate(sorted(self.alphabet))}
        self.idx_to_symbol = {i: s for s, i in self.symbol_to_idx.items()}

        # Delegate to subclass implementation
        self._fit_impl(sequence)
        self.is_fitted = True

        return self

    @abstractmethod
    def _fit_impl(self, sequence: Union[str, List[Any]]) -> None:
        """
        Internal method to be implemented by subclasses.

        Args:
            sequence: Training sequence
        """
        pass

    def predict_next(self, context: Union[str, List[Any]]) -> Any:
        """
        Predict the most likely next symbol given context.

        Args:
            context: Previous symbols (context)

        Returns:
            Most likely next symbol
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")

        proba = self.predict_proba(context)
        if not proba:
            # If no prediction possible, return random symbol
            return list(self.alphabet)[0] if self.alphabet else None

        # Return symbol with highest probability
        return max(proba.items(), key=lambda x: x[1])[0]

    def predict_proba(self, context: Union[str, List[Any]]) -> Dict[Any, float]:
        """
        Get probability distribution over next symbols.

        Args:
            context: Previous symbols (context)

        Returns:
            Dictionary mapping symbols to probabilities
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")

        # Limit context length if specified
        if self.max_context_length is not None and len(context) > self.max_context_length:
            context = context[-self.max_context_length:]

        return self._predict_proba_impl(context)

    @abstractmethod
    def _predict_proba_impl(self, context: Union[str, List[Any]]) -> Dict[Any, float]:
        """
        Internal method to compute probability distribution.
        Must be implemented by subclasses.

        Args:
            context: Previous symbols (limited to max_context_length)

        Returns:
            Dictionary mapping symbols to probabilities (should sum to ~1.0)
        """
        pass

    def predict_sequence(self,
                        initial_context: Union[str, List[Any]],
                        length: int,
                        return_proba: bool = False) -> Union[List[Any], List[Tuple[Any, float]]]:
        """
        Generate a sequence by iteratively predicting next symbols.

        Args:
            initial_context: Starting context
            length: Number of symbols to generate
            return_proba: If True, return (symbol, probability) tuples

        Returns:
            Generated sequence (list of symbols or (symbol, prob) tuples)
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")

        sequence = []
        context = list(initial_context) if isinstance(initial_context, str) else list(initial_context)

        for _ in range(length):
            proba = self.predict_proba(context)
            if not proba:
                break

            next_symbol = max(proba.items(), key=lambda x: x[1])[0]
            next_prob = proba[next_symbol]

            if return_proba:
                sequence.append((next_symbol, next_prob))
            else:
                sequence.append(next_symbol)

            context.append(next_symbol)

        return sequence

    def evaluate(self,
                test_sequence: Union[str, List[Any]],
                min_context: int = 0) -> Dict[str, float]:
        """
        Evaluate predictor on test sequence.

        Args:
            test_sequence: Sequence to evaluate on
            min_context: Minimum context length before starting evaluation

        Returns:
            Dictionary with metrics: accuracy, perplexity, log_loss, bits_per_symbol
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before evaluation")

        if len(test_sequence) <= min_context:
            raise ValueError("Test sequence too short for given min_context")

        n_predictions = 0
        n_correct = 0
        total_log_prob = 0.0

        # Start from min_context
        for i in range(min_context, len(test_sequence)):
            context = test_sequence[:i]
            true_symbol = test_sequence[i]

            # Get prediction
            predicted_symbol = self.predict_next(context)
            if predicted_symbol == true_symbol:
                n_correct += 1

            # Get probability distribution
            proba = self.predict_proba(context)

            # Get probability assigned to true symbol
            true_prob = proba.get(true_symbol, 1e-10)  # Small epsilon to avoid log(0)
            total_log_prob += np.log(true_prob)

            n_predictions += 1

        # Calculate metrics
        accuracy = n_correct / n_predictions if n_predictions > 0 else 0.0
        avg_log_prob = total_log_prob / n_predictions if n_predictions > 0 else 0.0
        log_loss = -avg_log_prob  # Negative log likelihood
        perplexity = np.exp(log_loss)
        bits_per_symbol = log_loss / np.log(2)

        return {
            'accuracy': accuracy,
            'perplexity': perplexity,
            'log_loss': log_loss,
            'bits_per_symbol': bits_per_symbol,
            'n_predictions': n_predictions,
            'n_correct': n_correct
        }

    def __repr__(self) -> str:
        fitted_str = "fitted" if self.is_fitted else "not fitted"
        alphabet_str = f"alphabet_size={self.alphabet_size}" if self.is_fitted else "no alphabet"
        return f"{self.__class__.__name__}({fitted_str}, {alphabet_str})"
