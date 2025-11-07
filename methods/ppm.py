"""
Prediction by Partial Matching (PPM) implementation.

PPM is a powerful variable-order compression algorithm that backs off
from longer to shorter contexts when predicting.
"""

from collections import Counter, defaultdict
from typing import Union, List, Any, Dict, Optional
import sys
sys.path.append('..')

from ..base import SequencePredictor


class ContextNode:
    """
    Node in the context trie for PPM.

    Each node represents a context and stores:
    - Counts of symbols that follow this context
    - Total count of symbols seen after this context
    - Children nodes for longer contexts
    """

    def __init__(self):
        self.symbol_counts = Counter()  # symbol -> count
        self.total_count = 0
        self.children = {}  # symbol -> ContextNode (for building longer contexts)

    def add_occurrence(self, symbol: Any):
        """Add occurrence of symbol following this context."""
        self.symbol_counts[symbol] += 1
        self.total_count += 1

    def get_symbols(self):
        """Get set of symbols that have occurred in this context."""
        return set(self.symbol_counts.keys())

    def get_count(self, symbol: Any) -> int:
        """Get count of specific symbol."""
        return self.symbol_counts.get(symbol, 0)


class PPMPredictor(SequencePredictor):
    """
    Prediction by Partial Matching (PPM) algorithm.

    Implements PPM-C variant, which uses the number of distinct symbols
    seen in a context to calculate escape probabilities.

    PPM builds a trie of contexts and uses a backoff strategy:
    - Try to predict from longest context
    - If symbol not seen, escape to shorter context
    - Continue until symbol found or reach uniform distribution

    Reference:
        Cleary, J. and Witten, I. (1984). "Data compression using adaptive coding
        and partial string matching". IEEE Transactions on Communications.
    """

    def __init__(self, max_order: int = 5):
        """
        Initialize PPM predictor.

        Args:
            max_order: Maximum context order to consider
        """
        super().__init__(max_context_length=max_order)
        self.max_order = max_order

        # Root node represents empty context
        self.root = ContextNode()

        # Store all contexts in a dictionary for fast lookup
        # Key is tuple of context symbols, value is ContextNode
        self.contexts = {tuple(): self.root}

    def _fit_impl(self, sequence: Union[str, List[Any]]) -> None:
        """
        Build context trie from training sequence.

        Args:
            sequence: Training sequence
        """
        if isinstance(sequence, str):
            sequence = list(sequence)

        # Build trie by processing sequence
        for i in range(len(sequence)):
            current_symbol = sequence[i]

            # Add to all contexts of different orders
            for order in range(min(i + 1, self.max_order + 1)):
                # Get context of length 'order'
                if order == 0:
                    context = tuple()
                else:
                    context = tuple(sequence[i - order:i])

                # Get or create node for this context
                if context not in self.contexts:
                    self.contexts[context] = ContextNode()

                node = self.contexts[context]
                node.add_occurrence(current_symbol)

    def _calculate_escape_probability(self, node: ContextNode) -> float:
        """
        Calculate escape probability for PPM-C.

        PPM-C uses: escape_prob = c / (n + c)
        where c = number of distinct symbols seen in this context
              n = total count of symbols in this context

        Args:
            node: Context node

        Returns:
            Escape probability
        """
        if node.total_count == 0:
            return 1.0

        num_distinct = len(node.get_symbols())
        return num_distinct / (node.total_count + num_distinct)

    def _predict_proba_impl(self, context: Union[str, List[Any]]) -> Dict[Any, float]:
        """
        Predict using PPM backoff strategy.

        Args:
            context: Previous symbols

        Returns:
            Probability distribution over next symbols
        """
        if isinstance(context, str):
            context = list(context)

        # Initialize probabilities for all symbols
        probabilities = {symbol: 0.0 for symbol in self.alphabet}

        # Track which symbols have been excluded (already assigned probability)
        excluded_symbols = set()

        # Accumulated escape probability (starts at 1.0)
        escape_product = 1.0

        # Try contexts from longest to shortest
        max_context_len = min(len(context), self.max_order)

        for context_len in range(max_context_len, -1, -1):
            # Get context
            if context_len == 0:
                ctx = tuple()
            else:
                ctx = tuple(context[-context_len:])

            # Check if we have this context
            if ctx not in self.contexts:
                continue

            node = self.contexts[ctx]

            if node.total_count == 0:
                continue

            # Calculate escape probability for this context
            escape_prob = self._calculate_escape_probability(node)

            # Probability mass available at this level
            available_mass = escape_product * (1.0 - escape_prob)

            # Get symbols that can be predicted at this level
            # (symbols seen in this context but not yet excluded)
            predictable_symbols = node.get_symbols() - excluded_symbols

            if predictable_symbols:
                # Calculate total count of non-excluded symbols
                total_count_available = sum(
                    node.get_count(sym) for sym in predictable_symbols
                )

                # Distribute probability mass among predictable symbols
                for symbol in predictable_symbols:
                    count = node.get_count(symbol)
                    prob_at_this_level = count / node.total_count
                    probabilities[symbol] += available_mass * prob_at_this_level

                # Mark these symbols as excluded for shorter contexts
                excluded_symbols.update(predictable_symbols)

            # Update escape product for next level
            escape_product *= escape_prob

            # If all symbols have been seen, no need to go further
            if len(excluded_symbols) == self.alphabet_size:
                break

        # Assign remaining probability mass uniformly to unseen symbols
        if escape_product > 0 and len(excluded_symbols) < self.alphabet_size:
            unseen_symbols = set(self.alphabet) - excluded_symbols
            if unseen_symbols:
                uniform_prob = escape_product / len(unseen_symbols)
                for symbol in unseen_symbols:
                    probabilities[symbol] += uniform_prob

        # Normalize to ensure sum is exactly 1.0
        total_prob = sum(probabilities.values())
        if total_prob > 0:
            probabilities = {s: p / total_prob for s, p in probabilities.items()}
        else:
            # Fallback to uniform if something went wrong
            uniform = 1.0 / self.alphabet_size
            probabilities = {s: uniform for s in self.alphabet}

        return probabilities

    def get_context_stats(self) -> Dict:
        """
        Get statistics about the learned contexts.

        Returns:
            Dictionary with statistics
        """
        stats = {
            'total_contexts': len(self.contexts),
            'contexts_by_order': defaultdict(int),
            'total_observations': 0
        }

        for context, node in self.contexts.items():
            order = len(context)
            stats['contexts_by_order'][order] += 1
            stats['total_observations'] += node.total_count

        return dict(stats)

    def __repr__(self) -> str:
        fitted_str = "fitted" if self.is_fitted else "not fitted"
        if self.is_fitted:
            num_contexts = len(self.contexts)
            return f"PPMPredictor(max_order={self.max_order}, {fitted_str}, contexts={num_contexts})"
        return f"PPMPredictor(max_order={self.max_order}, {fitted_str})"
