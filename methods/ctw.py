"""
Context Tree Weighting (CTW) implementation.

CTW is a theoretically optimal algorithm for sequence prediction
that weights predictions from all context depths simultaneously.
"""

from typing import Union, List, Any, Dict, Optional
import math
import sys
sys.path.append('..')

from ..base import SequencePredictor


class CTWNode:
    """
    Node in the context tree for CTW.

    Each node maintains:
    - Symbol counts for KT estimator
    - Log probabilities (KT and weighted)
    - Children nodes
    """

    def __init__(self, alphabet_size: int):
        self.alphabet_size = alphabet_size
        self.symbol_counts = {}  # symbol -> count
        self.total_count = 0

        # Log probabilities (computed incrementally)
        self.log_p_kt = 0.0  # Log probability using KT estimator at this node
        self.log_p_weighted = 0.0  # Log weighted probability

        # Children for deeper contexts
        self.children = {}  # symbol -> CTWNode

    def update_kt_probability(self, symbol: Any):
        """
        Update KT estimator probability after seeing a symbol.

        The KT estimator uses: P(symbol | history) = (count(symbol) + 0.5) / (total + 0.5 * |alphabet|)

        Args:
            symbol: Symbol observed
        """
        # Get current count
        count = self.symbol_counts.get(symbol, 0)

        # KT probability for this symbol
        # P(symbol) = (count + 0.5) / (total + 0.5 * alphabet_size)
        p_symbol = (count + 0.5) / (self.total_count + 0.5 * self.alphabet_size)

        # Update log probability
        self.log_p_kt += math.log(p_symbol)

        # Update counts
        self.symbol_counts[symbol] = count + 1
        self.total_count += 1

    def get_kt_probability(self, symbol: Any) -> float:
        """
        Get KT probability for next symbol without updating.

        Args:
            symbol: Symbol to predict

        Returns:
            Probability of symbol
        """
        count = self.symbol_counts.get(symbol, 0)
        p_symbol = (count + 0.5) / (self.total_count + 0.5 * self.alphabet_size)
        return p_symbol

    def get_kt_distribution(self, alphabet: set) -> Dict[Any, float]:
        """
        Get KT probability distribution over all symbols.

        Args:
            alphabet: Set of all possible symbols

        Returns:
            Dictionary mapping symbols to probabilities
        """
        probs = {}
        normalizer = self.total_count + 0.5 * self.alphabet_size

        for symbol in alphabet:
            count = self.symbol_counts.get(symbol, 0)
            probs[symbol] = (count + 0.5) / normalizer

        return probs


class CTWPredictor(SequencePredictor):
    """
    Context Tree Weighting algorithm.

    CTW builds a context tree and weights predictions from all
    depths optimally. It's provably minimax optimal for bounded-depth
    Markov sources.

    The weighting factor (beta) determines how to combine:
    - Local prediction (using KT estimator at current node)
    - Recursive prediction (using children nodes)

    P_weighted = beta * P_kt + (1 - beta) * P_children

    For most cases, beta = 0.5 is optimal.

    Best for: Small alphabets (2-10 symbols), moderate context depth (5-10).

    Reference:
        Willems, F.M.J., Shtarkov, Y.M., and Tjalkens, T.J. (1995).
        "The context-tree weighting method: basic properties".
        IEEE Transactions on Information Theory.
    """

    def __init__(self, max_depth: int = 8, beta: float = 0.5):
        """
        Initialize CTW predictor.

        Args:
            max_depth: Maximum context depth
            beta: Weighting factor (0.5 is standard, optimal for many cases)
        """
        super().__init__(max_context_length=max_depth)
        self.max_depth = max_depth
        self.beta = beta
        self.root = None

    def _fit_impl(self, sequence: Union[str, List[Any]]) -> None:
        """
        Build context tree with weighted counts.

        Args:
            sequence: Training sequence
        """
        if isinstance(sequence, str):
            sequence = list(sequence)

        if self.alphabet_size > 20:
            import warnings
            warnings.warn(
                f"CTW not recommended for large alphabets (size={self.alphabet_size}). "
                f"Consider PPM or N-grams instead. Performance may be slow and memory-intensive."
            )

        # Initialize root
        self.root = CTWNode(self.alphabet_size)

        # Process sequence
        for i in range(len(sequence)):
            current_symbol = sequence[i]

            # Get context (up to max_depth symbols before current position)
            context_start = max(0, i - self.max_depth)
            context = sequence[context_start:i]

            # Update tree
            self._update_tree(self.root, list(context), current_symbol)

    def _update_tree(self, node: CTWNode, context: List[Any], symbol: Any):
        """
        Recursively update tree after observing a symbol.

        Args:
            node: Current node
            context: Remaining context (oldest to newest)
            symbol: Symbol observed
        """
        # Update KT probability at this node
        node.update_kt_probability(symbol)

        # If there's more context and we haven't reached max depth
        if context:
            # Get the oldest symbol in context (for building tree)
            context_symbol = context[0]
            remaining_context = context[1:]

            # Get or create child node
            if context_symbol not in node.children:
                node.children[context_symbol] = CTWNode(self.alphabet_size)

            child = node.children[context_symbol]

            # Recursively update child
            self._update_tree(child, remaining_context, symbol)

            # Update weighted probability at current node
            # P_weighted = beta * P_kt + (1 - beta) * P_child
            # In log space: log(P_w) = log(beta * exp(log_p_kt) + (1-beta) * exp(log_p_child))

            # For numerical stability, use log-sum-exp trick
            log_term1 = math.log(self.beta) + node.log_p_kt
            log_term2 = math.log(1 - self.beta) + child.log_p_weighted

            # log(exp(a) + exp(b)) = max(a,b) + log(1 + exp(-|a-b|))
            max_log = max(log_term1, log_term2)
            node.log_p_weighted = max_log + math.log(
                math.exp(log_term1 - max_log) + math.exp(log_term2 - max_log)
            )
        else:
            # Leaf or no more context: weighted probability equals KT probability
            node.log_p_weighted = node.log_p_kt

    def _predict_proba_impl(self, context: Union[str, List[Any]]) -> Dict[Any, float]:
        """
        Predict using weighted context tree.

        Args:
            context: Previous symbols

        Returns:
            Probability distribution over next symbols
        """
        if isinstance(context, str):
            context = list(context)

        # Limit context to max_depth
        if len(context) > self.max_depth:
            context = context[-self.max_depth:]

        # Get weighted probabilities for each possible next symbol
        probabilities = {}

        for symbol in self.alphabet:
            # Calculate probability of this symbol using weighted tree
            prob = self._calculate_symbol_probability(
                self.root, list(context), symbol
            )
            probabilities[symbol] = prob

        # Normalize
        total = sum(probabilities.values())
        if total > 0:
            probabilities = {s: p / total for s, p in probabilities.items()}
        else:
            # Fallback to uniform
            uniform = 1.0 / self.alphabet_size
            probabilities = {s: uniform for s in self.alphabet}

        return probabilities

    def _calculate_symbol_probability(self,
                                     node: CTWNode,
                                     context: List[Any],
                                     symbol: Any) -> float:
        """
        Calculate weighted probability of a symbol given context.

        Args:
            node: Current node in tree
            context: Remaining context (oldest to newest)
            symbol: Symbol to predict

        Returns:
            Weighted probability
        """
        # Get KT probability at this node
        p_kt = node.get_kt_probability(symbol)

        # If no more context, return KT probability
        if not context:
            return p_kt

        # Get child probability
        context_symbol = context[0]
        remaining_context = context[1:]

        if context_symbol in node.children:
            child = node.children[context_symbol]
            p_child = self._calculate_symbol_probability(
                child, remaining_context, symbol
            )
        else:
            # If child doesn't exist, use KT probability as fallback
            p_child = p_kt

        # Weighted combination
        p_weighted = self.beta * p_kt + (1 - self.beta) * p_child

        return p_weighted

    def get_tree_stats(self) -> Dict:
        """
        Get statistics about the context tree.

        Returns:
            Dictionary with tree statistics
        """
        if self.root is None:
            return {'error': 'Tree not built yet'}

        stats = {
            'max_depth': self.max_depth,
            'total_nodes': 0,
            'nodes_by_depth': {},
            'total_observations': self.root.total_count
        }

        def count_nodes(node: CTWNode, depth: int):
            stats['total_nodes'] += 1
            if depth not in stats['nodes_by_depth']:
                stats['nodes_by_depth'][depth] = 0
            stats['nodes_by_depth'][depth] += 1

            for child in node.children.values():
                count_nodes(child, depth + 1)

        count_nodes(self.root, 0)

        return stats

    def __repr__(self) -> str:
        fitted_str = "fitted" if self.is_fitted else "not fitted"
        if self.is_fitted and self.root:
            stats = self.get_tree_stats()
            return (f"CTWPredictor(max_depth={self.max_depth}, beta={self.beta}, "
                   f"{fitted_str}, nodes={stats['total_nodes']})")
        return f"CTWPredictor(max_depth={self.max_depth}, beta={self.beta}, {fitted_str})"


class BinaryCTWPredictor(CTWPredictor):
    """
    Optimized CTW for binary alphabets.

    Binary CTW is more efficient and has cleaner theory than general CTW.
    Use this for binary (2-symbol) sequences.

    For binary sequences, beta=0.5 is provably optimal.
    """

    def __init__(self, max_depth: int = 16):
        """
        Initialize binary CTW predictor.

        Args:
            max_depth: Maximum context depth (can be larger for binary)
        """
        super().__init__(max_depth=max_depth, beta=0.5)

    def _fit_impl(self, sequence: Union[str, List[Any]]) -> None:
        """
        Build binary context tree.

        Args:
            sequence: Binary training sequence
        """
        # First, call parent to set up alphabet
        super()._fit_impl(sequence)

        # Verify binary
        if self.alphabet_size != 2:
            raise ValueError(
                f"BinaryCTWPredictor requires binary alphabet, got {self.alphabet_size} symbols. "
                f"Alphabet: {self.alphabet}"
            )

    def __repr__(self) -> str:
        fitted_str = "fitted" if self.is_fitted else "not fitted"
        if self.is_fitted and self.root:
            stats = self.get_tree_stats()
            return (f"BinaryCTWPredictor(max_depth={self.max_depth}, "
                   f"{fitted_str}, nodes={stats['total_nodes']})")
        return f"BinaryCTWPredictor(max_depth={self.max_depth}, {fitted_str})"
