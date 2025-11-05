"""
Self-Improving Neural Network Framework
====================================

A comprehensive, modular framework for building self-improving AI systems that
continuously evolve through meta-learning, evolutionary strategies, continual learning,
and cross-domain generalization with full explainability support.

Author: Research Team
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Research Team"
__email__ = "research@example.com"

from .core.base import BaseModel
from .models.prototypical import PrototypicalNetwork
from .training.trainer import Trainer
from .evolution.strategy import EvolutionaryStrategy

__all__ = [
    "BaseModel",
    "PrototypicalNetwork", 
    "Trainer",
    "EvolutionaryStrategy"
]
