"""Training module for the Self-Improving Neural Network framework."""

from .trainer import MetaLearningTrainer, ContinualLearningTrainer
from .ewc import EWC, OnlineEWC, PackNet
from .replay import ReplayBuffer, BalancedReplayBuffer, PrioritizedReplayBuffer

__all__ = [
    "MetaLearningTrainer", "ContinualLearningTrainer", 
    "EWC", "OnlineEWC", "PackNet",
    "ReplayBuffer", "BalancedReplayBuffer", "PrioritizedReplayBuffer"
]
