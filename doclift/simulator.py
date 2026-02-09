"""
Simulator for document personalization with ground-truth uplift functions.

This module creates a synthetic environment where we know the true causal effects
of different UX interventions. This allows us to:
1. Generate logged interaction data under a behavior policy
2. Evaluate uplift models against ground truth
3. Measure regret of online learning algorithms
"""

import numpy as np
from typing import Tuple, Optional, Dict, Literal
from dataclasses import dataclass

from .config import SimulatorConfig, FeatureConfig, ActionConfig


class GroundTruthUplift:
    """
    Ground-truth heterogeneous treatment effect function τ(x, a).
    
    This models realistic interaction effects between context and actions:
    - Different actions work better for different user/document types
    - Non-linear effects (e.g., font size helps on mobile but hurts on desktop)
    - Action-specific response patterns
    
    Causal Assumptions:
    - Unconfoundedness: All confounders are in x
    - SUTVA: No interference between users
    - Overlap: All actions have non-zero probability
    """
    
    def __init__(self, feature_config: FeatureConfig, action_config: ActionConfig, 
                 noise_std: float = 0.1, seed: int = 42):
        self.feature_config = feature_config
        self.action_config = action_config
        self.noise_std = noise_std
        self.rng = np.random.RandomState(seed)
        
        # Generate random but consistent uplift parameters
        self.n_features = feature_config.total_features
        self.n_actions = action_config.n_actions
        
        # Action-specific feature weights (models heterogeneity)
        self.action_weights = self.rng.randn(self.n_actions, self.n_features) * 0.3
        
        # Interaction terms (e.g., mobile × font_size)
        self.interaction_weights = self.rng.randn(self.n_actions, 3) * 0.5
        
    def compute_uplift(self, x: np.ndarray, action: int) -> float:
        """
        Compute true uplift τ(x, a) for given context and action.
        
        Args:
            x: Context features (n_features,)
            action: Action ID
            
        Returns:
            True causal effect of action vs. control
        """
        # Linear component: action-specific feature interactions
        linear_effect = np.dot(self.action_weights[action], x)
        
        # Non-linear interactions (hand-crafted for realism)
        # Interaction 1: Mobile users benefit more from summaries
        mobile_summary = x[0] * (action == 0) * 0.3  # Assume x[0] is device indicator
        
        # Interaction 2: Long documents benefit from reordering
        long_reorder = x[5] * (action == 2) * 0.25  # Assume x[5] is doc length
        
        # Interaction 3: High scroll depth users don't need CTAs
        scroll_cta = -x[10] * (action == 3) * 0.2  # Assume x[10] is scroll depth
        
        interaction_effect = mobile_summary + long_reorder + scroll_cta
        
        # Control action has zero uplift by definition
        if action == self.n_actions - 1:  # Assume last action is control
            return 0.0
        
        total_uplift = linear_effect + interaction_effect
        
        # Add small noise to make it stochastic
        noise = self.rng.normal(0, self.noise_std)
        
        return total_uplift + noise
    
    def compute_all_uplifts(self, x: np.ndarray) -> np.ndarray:
        """Compute uplift for all actions given context."""
        return np.array([self.compute_uplift(x, a) for a in range(self.n_actions)])


class BehaviorPolicy:
    """
    Logging policy that generates historical interaction data.
    
    This represents how actions were chosen in the past (e.g., random A/B test,
    biased heuristic, etc.). The quality of logged data depends on:
    - Exploration: Does it try all actions?
    - Overlap: P(a|x) > 0 for all a, x (required for unconfoundedness)
    """
    
    def __init__(self, config: SimulatorConfig, seed: int = 42):
        self.config = config
        self.action_config = config.action_config
        self.rng = np.random.RandomState(seed)
        
        # For softmax, we need action value estimates (use random for logging)
        if config.behavior_policy_type == "softmax":
            self.action_values = self.rng.randn(config.action_config.n_actions) * 0.1
    
    def select_action(self, x: np.ndarray) -> int:
        """
        Select action according to behavior policy.
        
        Args:
            x: Context features
            
        Returns:
            Selected action ID
        """
        if self.config.behavior_policy_type == "epsilon_greedy":
            # ε-greedy: random with probability ε, else best known action
            if self.rng.rand() < self.config.epsilon:
                return self.rng.randint(self.action_config.n_actions)
            else:
                # For logging, "best" is just random (no prior knowledge)
                return self.rng.randint(self.action_config.n_actions)
        
        elif self.config.behavior_policy_type == "softmax":
            # Softmax: sample proportional to exp(Q(a) / temperature)
            logits = self.action_values / self.config.temperature
            probs = np.exp(logits - np.max(logits))  # Numerical stability
            probs /= probs.sum()
            return self.rng.choice(self.action_config.n_actions, p=probs)
        
        else:
            raise ValueError(f"Unknown behavior policy: {self.config.behavior_policy_type}")
    
    def get_propensity(self, x: np.ndarray, action: int) -> float:
        """
        Get propensity score P(a|x) under behavior policy.
        
        This is needed for importance sampling in offline evaluation.
        """
        if self.config.behavior_policy_type == "epsilon_greedy":
            # Uniform exploration
            n_actions = self.action_config.n_actions
            return self.config.epsilon / n_actions + (1 - self.config.epsilon) / n_actions
        
        elif self.config.behavior_policy_type == "softmax":
            logits = self.action_values / self.config.temperature
            probs = np.exp(logits - np.max(logits))
            probs /= probs.sum()
            return probs[action]
        
        else:
            raise ValueError(f"Unknown behavior policy: {self.config.behavior_policy_type}")


class DocumentSimulator:
    """
    Synthetic environment for document personalization.
    
    Generates:
    - Context features x (user, document, behavioral, temporal)
    - Ground-truth uplift function τ(x, a)
    - Stochastic rewards r ~ Bernoulli(σ(baseline(x) + τ(x, a)))
    - Logged data under behavior policy
    """
    
    def __init__(self, config: SimulatorConfig, seed: int = 42):
        self.config = config
        self.rng = np.random.RandomState(seed)
        
        # Initialize ground truth and behavior policy
        self.ground_truth = GroundTruthUplift(
            config.feature_config, 
            config.action_config,
            noise_std=config.uplift_noise_std,
            seed=seed
        )
        
        self.behavior_policy = BehaviorPolicy(config, seed=seed + 1)
        
        # Baseline response function (expected reward under control)
        self.baseline_mean = config.baseline_mean
        self.baseline_std = config.baseline_std
    
    def generate_context(self) -> np.ndarray:
        """
        Generate random context features.
        
        Returns:
            x: Feature vector (n_features,)
        """
        n_features = self.config.feature_config.total_features
        
        # Generate features from standard normal (can be made more realistic)
        x = self.rng.randn(n_features)
        
        # Add some structure (e.g., categorical features)
        # Device type: one-hot encoded [mobile, desktop, tablet]
        device = self.rng.choice([0, 1, 2], p=[0.5, 0.4, 0.1])
        x[0] = 1.0 if device == 0 else 0.0  # Mobile indicator
        x[1] = 1.0 if device == 1 else 0.0  # Desktop indicator
        
        # Normalize other features to [0, 1] range
        x[2:] = (x[2:] - x[2:].mean()) / (x[2:].std() + 1e-8)
        x[2:] = np.clip(x[2:], -2, 2) / 4 + 0.5  # Roughly [0, 1]
        
        return x
    
    def compute_baseline(self, x: np.ndarray) -> float:
        """
        Compute baseline response E[Y(control)|x].
        
        This is the expected reward if we do nothing (control action).
        """
        # Simple linear baseline with some feature dependence
        baseline = self.baseline_mean + np.dot(x[:5], self.rng.randn(5)) * self.baseline_std
        return np.clip(baseline, 0.05, 0.95)  # Keep in valid probability range
    
    def generate_reward(self, x: np.ndarray, action: int) -> int:
        """
        Generate stochastic binary reward.
        
        Args:
            x: Context features
            action: Chosen action
            
        Returns:
            r: Binary reward (0 or 1)
        """
        # Compute response probability: P(r=1|x,a) = σ(baseline(x) + τ(x,a))
        baseline = self.compute_baseline(x)
        uplift = self.ground_truth.compute_uplift(x, action)
        
        # Logistic response model
        logit = np.log(baseline / (1 - baseline)) + uplift
        prob = 1 / (1 + np.exp(-logit))
        
        # Add reward noise
        prob = np.clip(prob + self.rng.normal(0, self.config.reward_noise), 0, 1)
        
        # Sample binary reward
        reward = self.rng.binomial(1, prob)
        
        return reward
    
    def generate_logged_data(self, n_samples: int) -> Dict[str, np.ndarray]:
        """
        Generate logged interaction data under behavior policy.
        
        This simulates historical A/B test data or logged interactions.
        
        Args:
            n_samples: Number of interactions to generate
            
        Returns:
            Dictionary with:
            - contexts: (n_samples, n_features)
            - actions: (n_samples,)
            - rewards: (n_samples,)
            - propensities: (n_samples,) - for IPS
            - true_uplifts: (n_samples, n_actions) - for evaluation only
        """
        contexts = []
        actions = []
        rewards = []
        propensities = []
        true_uplifts = []
        
        for _ in range(n_samples):
            # Generate context
            x = self.generate_context()
            
            # Behavior policy selects action
            a = self.behavior_policy.select_action(x)
            
            # Observe reward
            r = self.generate_reward(x, a)
            
            # Record propensity (for offline evaluation)
            p = self.behavior_policy.get_propensity(x, a)
            
            # Record ground truth (for evaluation only, not available in real world)
            tau = self.ground_truth.compute_all_uplifts(x)
            
            contexts.append(x)
            actions.append(a)
            rewards.append(r)
            propensities.append(p)
            true_uplifts.append(tau)
        
        return {
            "contexts": np.array(contexts),
            "actions": np.array(actions),
            "rewards": np.array(rewards),
            "propensities": np.array(propensities),
            "true_uplifts": np.array(true_uplifts),
        }
    
    def get_optimal_action(self, x: np.ndarray) -> int:
        """
        Get oracle optimal action for context x.
        
        This is only available in simulation (not in real world).
        Used for computing regret.
        """
        uplifts = self.ground_truth.compute_all_uplifts(x)
        return int(np.argmax(uplifts))
    
    def get_optimal_reward_prob(self, x: np.ndarray) -> float:
        """Get expected reward under optimal action."""
        optimal_action = self.get_optimal_action(x)
        baseline = self.compute_baseline(x)
        uplift = self.ground_truth.compute_uplift(x, optimal_action)
        
        logit = np.log(baseline / (1 - baseline)) + uplift
        prob = 1 / (1 + np.exp(-logit))
        
        return prob
