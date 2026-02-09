"""
Baseline policies for comparison.

Implements:
- Random: Uniform random action selection
- Static Best: Oracle best action (uses ground truth)
- Epsilon-Greedy: Simple exploration strategy
"""

import numpy as np
from typing import Optional

from .config import BanditConfig


class BaselinePolicy:
    """Base class for baseline policies."""
    
    def __init__(self, n_actions: int, seed: int = 42):
        self.n_actions = n_actions
        self.rng = np.random.RandomState(seed)
        self.t = 0
    
    def select_action(self, context: np.ndarray) -> int:
        """Select action for given context."""
        raise NotImplementedError
    
    def update(self, context: np.ndarray, action: int, reward: float):
        """Update policy (if applicable)."""
        self.t += 1


class RandomPolicy(BaselinePolicy):
    """
    Random baseline: uniform action selection.
    
    This is the simplest baseline. Expected regret grows linearly with T.
    """
    
    def select_action(self, context: np.ndarray) -> int:
        """Select action uniformly at random."""
        return self.rng.randint(self.n_actions)


class StaticBestPolicy(BaselinePolicy):
    """
    Oracle baseline: always select best action.
    
    This requires knowledge of ground truth (only available in simulation).
    Used to compute regret upper bound.
    """
    
    def __init__(self, n_actions: int, simulator, seed: int = 42):
        super().__init__(n_actions, seed)
        self.simulator = simulator
    
    def select_action(self, context: np.ndarray) -> int:
        """Select oracle optimal action."""
        return self.simulator.get_optimal_action(context)


class EpsilonGreedyPolicy(BaselinePolicy):
    """
    Epsilon-greedy policy: simple exploration strategy.
    
    Algorithm:
    - With probability ε: explore (random action)
    - With probability 1-ε: exploit (best known action)
    - Maintains running average reward for each action
    
    Exploration-Exploitation Tradeoff:
    - ε controls exploration rate
    - Fixed ε → linear regret (never stops exploring)
    - Decaying ε → sublinear regret (but slower than UCB/TS)
    """
    
    def __init__(self, n_actions: int, epsilon: float = 0.1, 
                 decay: bool = False, seed: int = 42):
        """
        Initialize epsilon-greedy policy.
        
        Args:
            n_actions: Number of actions
            epsilon: Exploration probability
            decay: If True, decay epsilon over time
            seed: Random seed
        """
        super().__init__(n_actions, seed)
        self.epsilon_init = epsilon
        self.epsilon = epsilon
        self.decay = decay
        
        # Track average reward per action (context-free)
        self.action_counts = np.zeros(n_actions)
        self.action_values = np.zeros(n_actions)
    
    def select_action(self, context: np.ndarray) -> int:
        """
        Select action using epsilon-greedy strategy.
        
        Args:
            context: Feature vector (not used in this simple version)
            
        Returns:
            Selected action
        """
        # Decay epsilon over time if enabled
        if self.decay and self.t > 0:
            self.epsilon = self.epsilon_init / np.sqrt(self.t + 1)
        
        # Explore with probability epsilon
        if self.rng.rand() < self.epsilon:
            return self.rng.randint(self.n_actions)
        
        # Exploit: choose action with highest average reward
        # Break ties randomly
        best_value = self.action_values.max()
        best_actions = np.where(self.action_values == best_value)[0]
        return self.rng.choice(best_actions)
    
    def update(self, context: np.ndarray, action: int, reward: float):
        """
        Update action value estimates.
        
        Args:
            context: Feature vector
            action: Chosen action
            reward: Observed reward
        """
        self.action_counts[action] += 1
        
        # Incremental average update
        n = self.action_counts[action]
        self.action_values[action] += (reward - self.action_values[action]) / n
        
        super().update(context, action, reward)


class ContextualEpsilonGreedy(BaselinePolicy):
    """
    Contextual epsilon-greedy using linear model.
    
    Similar to LinUCB but with fixed epsilon exploration instead of UCB.
    """
    
    def __init__(self, n_actions: int, n_features: int, 
                 epsilon: float = 0.1, lambda_reg: float = 1.0, seed: int = 42):
        super().__init__(n_actions, seed)
        self.epsilon = epsilon
        self.lambda_reg = lambda_reg
        self.n_features = n_features
        
        # Per-action linear models
        self.A = {a: lambda_reg * np.eye(n_features) for a in range(n_actions)}
        self.b = {a: np.zeros(n_features) for a in range(n_actions)}
        self.theta = {a: np.zeros(n_features) for a in range(n_actions)}
    
    def select_action(self, context: np.ndarray) -> int:
        """Select action using epsilon-greedy with linear model."""
        # Explore with probability epsilon
        if self.rng.rand() < self.epsilon:
            return self.rng.randint(self.n_actions)
        
        # Exploit: choose action with highest predicted reward
        values = np.array([self.theta[a] @ context for a in range(self.n_actions)])
        return int(np.argmax(values))
    
    def update(self, context: np.ndarray, action: int, reward: float):
        """Update linear model for chosen action."""
        self.A[action] += np.outer(context, context)
        self.b[action] += reward * context
        self.theta[action] = np.linalg.solve(self.A[action], self.b[action])
        
        super().update(context, action, reward)
