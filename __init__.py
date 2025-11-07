"""
Sequence Prediction Framework

A modular framework for discrete symbol sequence prediction.
Supports various algorithms from classical (N-grams, PPM) to modern (neural networks).
"""

from .base import SequencePredictor
from .metrics import evaluate_predictor, compute_metrics

__all__ = ['SequencePredictor', 'evaluate_predictor', 'compute_metrics']
