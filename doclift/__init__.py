"""
DocLift: Causal Personalization & Contextual Bandit System

A system for optimizing document UX actions using causal uplift modeling
combined with online reinforcement learning (contextual bandits).
"""

__version__ = "0.1.0"

from .simulator import DocumentSimulator, BehaviorPolicy
from .uplift_models import TLearner, XLearner
from .bandits import LinUCB, ThompsonSampling
from .baselines import RandomPolicy, StaticBestPolicy, EpsilonGreedyPolicy

__all__ = [
    "DocumentSimulator",
    "BehaviorPolicy",
    "TLearner",
    "XLearner",
    "LinUCB",
    "ThompsonSampling",
    "RandomPolicy",
    "StaticBestPolicy",
    "EpsilonGreedyPolicy",
]
