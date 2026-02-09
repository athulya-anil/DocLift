"""
Contextual bandit algorithms for online learning.

Implements:
- LinUCB: Linear upper confidence bound
- Thompson Sampling: Bayesian posterior sampling

These algorithms balance exploration and exploitation to maximize
cumulative reward in the document personalization setting.
"""

import numpy as np
from typing import Optional, Dict
from scipy.stats import multivariate_normal

from .config import BanditConfig


class ContextualBandit:
    """Base class for contextual bandit algorithms."""
    
    def __init__(self, config: BanditConfig):
        self.config = config
        self.n_actions = config.action_config.n_actions
        self.n_features = config.feature_config.total_features
        self.t = 0  # Time step
        
    def select_action(self, context: np.ndarray) -> int:
        """Select action for given context."""
        raise NotImplementedError
    
    def update(self, context: np.ndarray, action: int, reward: float):
        """Update model with observed reward."""
        raise NotImplementedError
    
    def get_action_values(self, context: np.ndarray) -> np.ndarray:
        """Get estimated value for each action (for analysis)."""
        raise NotImplementedError


class LinUCB(ContextualBandit):
    """
    Linear Upper Confidence Bound (LinUCB) algorithm.
    
    Algorithm:
    - Model: E[r|x,a] = θₐᵀx
    - For each action a, maintain:
      - Aₐ = XᵀX + λI (design matrix)
      - bₐ = Xᵀy (response vector)
      - θ̂ₐ = Aₐ⁻¹bₐ (ridge regression estimate)
    - Select action: argmax_a [θ̂ₐᵀx + α√(xᵀAₐ⁻¹x)]
      - First term: exploitation (expected reward)
      - Second term: exploration (uncertainty bonus)
    
    Theoretical guarantee:
    - Regret bound: O(√(dT log T)) where d = feature dim, T = time
    
    Exploration-Exploitation Tradeoff:
    - α controls exploration intensity
    - Higher α → more exploration
    - α = 0 → pure greedy (no exploration)
    - Typical values: α ∈ [0.1, 2.0]
    """
    
    def __init__(self, config: BanditConfig, uplift_init: Optional[np.ndarray] = None):
        """
        Initialize LinUCB.
        
        Args:
            config: Bandit configuration
            uplift_init: Optional uplift estimates for warm-start (n_actions, n_features)
        """
        super().__init__(config)
        
        self.alpha = config.linucb_alpha
        self.lambda_reg = config.linucb_lambda
        
        # Per-action parameters
        self.A = {}  # Design matrices
        self.b = {}  # Response vectors
        self.theta = {}  # Parameter estimates
        
        for a in range(self.n_actions):
            # Initialize with ridge prior
            self.A[a] = self.lambda_reg * np.eye(self.n_features)
            self.b[a] = np.zeros(self.n_features)
            
            # Warm-start with uplift estimates if provided
            if uplift_init is not None and config.use_uplift_init:
                # Use uplift estimates as initial θ with reduced confidence
                self.theta[a] = uplift_init[a] * config.uplift_init_weight
                self.b[a] = self.A[a] @ self.theta[a]
            else:
                self.theta[a] = np.zeros(self.n_features)
    
    def select_action(self, context: np.ndarray) -> int:
        """
        Select action using UCB rule.
        
        Args:
            context: Feature vector (n_features,)
            
        Returns:
            Selected action
        """
        ucb_values = np.zeros(self.n_actions)
        
        for a in range(self.n_actions):
            # Compute θ̂ₐᵀx (expected reward)
            expected_reward = self.theta[a] @ context
            
            # Compute uncertainty bonus: α√(xᵀAₐ⁻¹x)
            A_inv = np.linalg.inv(self.A[a])
            uncertainty = self.alpha * np.sqrt(context @ A_inv @ context)
            
            # UCB = exploitation + exploration
            ucb_values[a] = expected_reward + uncertainty
        
        # Select action with highest UCB
        action = int(np.argmax(ucb_values))
        self.t += 1
        
        return action
    
    def update(self, context: np.ndarray, action: int, reward: float):
        """
        Update parameters with observed reward.
        
        Args:
            context: Feature vector
            action: Chosen action
            reward: Observed reward
        """
        # Update design matrix: Aₐ ← Aₐ + xxᵀ
        self.A[action] += np.outer(context, context)
        
        # Update response vector: bₐ ← bₐ + rx
        self.b[action] += reward * context
        
        # Update parameter estimate: θ̂ₐ = Aₐ⁻¹bₐ
        self.theta[action] = np.linalg.solve(self.A[action], self.b[action])
    
    def get_action_values(self, context: np.ndarray) -> np.ndarray:
        """Get expected reward for each action (without exploration bonus)."""
        return np.array([self.theta[a] @ context for a in range(self.n_actions)])
    
    def get_ucb_values(self, context: np.ndarray) -> np.ndarray:
        """Get UCB values (expected reward + uncertainty)."""
        ucb_values = np.zeros(self.n_actions)
        for a in range(self.n_actions):
            expected_reward = self.theta[a] @ context
            A_inv = np.linalg.inv(self.A[a])
            uncertainty = self.alpha * np.sqrt(context @ A_inv @ context)
            ucb_values[a] = expected_reward + uncertainty
        return ucb_values


class ThompsonSampling(ContextualBandit):
    """
    Thompson Sampling for contextual bandits.
    
    Algorithm:
    - Bayesian approach: maintain posterior over θₐ for each action
    - Prior: θₐ ~ N(μ₀, Σ₀)
    - Likelihood: r | x, a, θₐ ~ N(θₐᵀx, σ²)
    - Posterior: θₐ | data ~ N(μₐ, Σₐ) (Gaussian conjugate prior)
    - Action selection: Sample θ̃ₐ ~ posterior, choose argmax_a θ̃ₐᵀx
    
    Exploration-Exploitation Tradeoff:
    - Exploration is automatic via posterior sampling
    - High uncertainty → wider posterior → more exploration
    - As data accumulates, posterior concentrates → less exploration
    - This is "probability matching": P(select a) ≈ P(a is optimal)
    
    Advantages over LinUCB:
    - Often more sample-efficient in practice
    - Natural Bayesian interpretation
    - No tuning parameter (like α in LinUCB)
    
    Disadvantages:
    - Requires sampling (slightly more computation)
    - Theoretical guarantees weaker than LinUCB
    """
    
    def __init__(self, config: BanditConfig, uplift_init: Optional[np.ndarray] = None):
        """
        Initialize Thompson Sampling.
        
        Args:
            config: Bandit configuration
            uplift_init: Optional uplift estimates for warm-start
        """
        super().__init__(config)
        
        self.noise_std = config.ts_noise_std
        
        # Posterior parameters (Gaussian)
        self.mu = {}  # Posterior mean
        self.Sigma = {}  # Posterior covariance
        self.Sigma_inv = {}  # Inverse covariance (for efficiency)
        
        for a in range(self.n_actions):
            # Prior: θₐ ~ N(μ₀, Σ₀)
            if uplift_init is not None and config.use_uplift_init:
                # Warm-start with uplift estimates
                self.mu[a] = uplift_init[a] * config.uplift_init_weight
            else:
                self.mu[a] = np.ones(self.n_features) * config.ts_prior_mean
            
            # Prior covariance
            self.Sigma[a] = (config.ts_prior_std ** 2) * np.eye(self.n_features)
            self.Sigma_inv[a] = np.linalg.inv(self.Sigma[a])
    
    def select_action(self, context: np.ndarray) -> int:
        """
        Select action via Thompson Sampling.
        
        Args:
            context: Feature vector
            
        Returns:
            Selected action
        """
        sampled_values = np.zeros(self.n_actions)
        
        for a in range(self.n_actions):
            # Sample θ̃ₐ from posterior N(μₐ, Σₐ)
            theta_sample = np.random.multivariate_normal(self.mu[a], self.Sigma[a])
            
            # Compute expected reward under sampled parameters
            sampled_values[a] = theta_sample @ context
        
        # Select action with highest sampled value
        action = int(np.argmax(sampled_values))
        self.t += 1
        
        return action
    
    def update(self, context: np.ndarray, action: int, reward: float):
        """
        Bayesian update of posterior.
        
        Uses Gaussian conjugate prior update:
        - Σ⁻¹_new = Σ⁻¹_old + (1/σ²)xxᵀ
        - μ_new = Σ_new(Σ⁻¹_old μ_old + (r/σ²)x)
        
        Args:
            context: Feature vector
            action: Chosen action
            reward: Observed reward
        """
        # Update precision matrix (inverse covariance)
        # Σ⁻¹ ← Σ⁻¹ + (1/σ²)xxᵀ
        self.Sigma_inv[action] += (1 / self.noise_std**2) * np.outer(context, context)
        
        # Compute new covariance
        self.Sigma[action] = np.linalg.inv(self.Sigma_inv[action])
        
        # Update mean
        # μ ← Σ(Σ⁻¹_old μ_old + (r/σ²)x)
        prior_term = self.Sigma_inv[action] @ self.mu[action]
        likelihood_term = (reward / self.noise_std**2) * context
        
        # Subtract the current update to get old precision contribution
        old_Sigma_inv = self.Sigma_inv[action] - (1 / self.noise_std**2) * np.outer(context, context)
        prior_term = old_Sigma_inv @ self.mu[action]
        
        self.mu[action] = self.Sigma[action] @ (prior_term + likelihood_term)
    
    def get_action_values(self, context: np.ndarray) -> np.ndarray:
        """Get posterior mean reward for each action."""
        return np.array([self.mu[a] @ context for a in range(self.n_actions)])
    
    def get_posterior_std(self, context: np.ndarray) -> np.ndarray:
        """Get posterior standard deviation for each action."""
        stds = np.zeros(self.n_actions)
        for a in range(self.n_actions):
            variance = context @ self.Sigma[a] @ context
            stds[a] = np.sqrt(variance)
        return stds
