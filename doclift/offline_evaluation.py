"""
Offline policy evaluation using logged data.

Implements:
- IPS (Inverse Propensity Scoring): Unbiased but high variance
- Doubly Robust: Combines model-based and IPS for lower variance
"""

import numpy as np
from typing import Dict, Callable, Optional

from .utils import compute_importance_weights, bootstrap_confidence_interval


def ips_estimator(contexts: np.ndarray, actions: np.ndarray, rewards: np.ndarray,
                 propensities: np.ndarray, target_policy: Callable,
                 clip_max: float = 10.0) -> float:
    """
    Inverse Propensity Scoring (IPS) estimator.
    
    Estimates value of target policy π using logged data from behavior policy π₀:
    
        V̂ᴵᴾˢ(π) = (1/n) Σᵢ [π(aᵢ|xᵢ) / π₀(aᵢ|xᵢ)] · rᵢ
    
    Properties:
    - Unbiased: E[V̂ᴵᴾˢ(π)] = V(π)
    - High variance when π and π₀ differ significantly
    - Requires overlap: π₀(a|x) > 0 whenever π(a|x) > 0
    
    Args:
        contexts: Feature matrix (n_samples, n_features)
        actions: Logged actions (n_samples,)
        rewards: Logged rewards (n_samples,)
        propensities: Behavior policy propensities π₀(a|x) (n_samples,)
        target_policy: Function that returns action probabilities
        clip_max: Maximum importance weight (for variance reduction)
        
    Returns:
        Estimated policy value
    """
    n = len(contexts)
    
    # Get target policy probabilities
    target_probs = np.array([
        target_policy(contexts[i])[actions[i]] 
        for i in range(n)
    ])
    
    # Compute importance weights
    weights = compute_importance_weights(target_probs, propensities, clip_max)
    
    # IPS estimate
    value = np.mean(weights * rewards)
    
    return value


def doubly_robust_estimator(contexts: np.ndarray, actions: np.ndarray, 
                            rewards: np.ndarray, propensities: np.ndarray,
                            target_policy: Callable, reward_model: Callable,
                            clip_max: float = 10.0) -> float:
    """
    Doubly Robust (DR) estimator.
    
    Combines model-based and IPS estimates:
    
        V̂ᴰᴿ(π) = (1/n) Σᵢ [μ̂(xᵢ, π(xᵢ)) + wᵢ(rᵢ - μ̂(xᵢ, aᵢ))]
    
    where:
    - μ̂(x, a) is a learned reward model
    - wᵢ = π(aᵢ|xᵢ) / π₀(aᵢ|xᵢ) is the importance weight
    
    Properties:
    - Unbiased if either μ̂ or π₀ is correct (double robustness!)
    - Lower variance than pure IPS
    - More robust to model misspecification than pure model-based
    
    Args:
        contexts: Feature matrix
        actions: Logged actions
        rewards: Logged rewards
        propensities: Behavior policy propensities
        target_policy: Function returning action probabilities
        reward_model: Function returning predicted rewards μ̂(x, a)
        clip_max: Maximum importance weight
        
    Returns:
        Estimated policy value
    """
    n = len(contexts)
    
    dr_values = []
    
    for i in range(n):
        x = contexts[i]
        a = actions[i]
        r = rewards[i]
        
        # Target policy probabilities
        pi_probs = target_policy(x)
        
        # Expected reward under target policy (model-based term)
        expected_reward = sum(pi_probs[a_prime] * reward_model(x, a_prime) 
                             for a_prime in range(len(pi_probs)))
        
        # Importance weight for observed action
        w = pi_probs[a] / propensities[i]
        w = min(w, clip_max)  # Clip for variance reduction
        
        # Correction term (IPS residual)
        correction = w * (r - reward_model(x, a))
        
        # DR estimate for this sample
        dr_values.append(expected_reward + correction)
    
    return np.mean(dr_values)


def evaluate_policy_offline(contexts: np.ndarray, actions: np.ndarray,
                           rewards: np.ndarray, propensities: np.ndarray,
                           target_policy: Callable, 
                           reward_model: Optional[Callable] = None,
                           n_bootstrap: int = 100,
                           seed: int = 42) -> Dict[str, float]:
    """
    Comprehensive offline policy evaluation.
    
    Args:
        contexts: Feature matrix
        actions: Logged actions
        rewards: Logged rewards
        propensities: Behavior policy propensities
        target_policy: Policy to evaluate
        reward_model: Optional reward model for DR estimator
        n_bootstrap: Number of bootstrap samples for confidence intervals
        seed: Random seed
        
    Returns:
        Dictionary with estimates and confidence intervals
    """
    results = {}
    
    # IPS estimate
    ips_value = ips_estimator(contexts, actions, rewards, propensities, target_policy)
    results['ips_value'] = ips_value
    
    # Bootstrap confidence interval for IPS
    rng = np.random.RandomState(seed)
    ips_bootstrap = []
    
    for _ in range(n_bootstrap):
        indices = rng.choice(len(contexts), size=len(contexts), replace=True)
        ips_boot = ips_estimator(
            contexts[indices], actions[indices], 
            rewards[indices], propensities[indices],
            target_policy
        )
        ips_bootstrap.append(ips_boot)
    
    results['ips_ci_lower'] = np.percentile(ips_bootstrap, 2.5)
    results['ips_ci_upper'] = np.percentile(ips_bootstrap, 97.5)
    results['ips_std'] = np.std(ips_bootstrap)
    
    # Doubly Robust estimate (if reward model provided)
    if reward_model is not None:
        dr_value = doubly_robust_estimator(
            contexts, actions, rewards, propensities,
            target_policy, reward_model
        )
        results['dr_value'] = dr_value
        
        # Bootstrap CI for DR
        dr_bootstrap = []
        for _ in range(n_bootstrap):
            indices = rng.choice(len(contexts), size=len(contexts), replace=True)
            dr_boot = doubly_robust_estimator(
                contexts[indices], actions[indices],
                rewards[indices], propensities[indices],
                target_policy, reward_model
            )
            dr_bootstrap.append(dr_boot)
        
        results['dr_ci_lower'] = np.percentile(dr_bootstrap, 2.5)
        results['dr_ci_upper'] = np.percentile(dr_bootstrap, 97.5)
        results['dr_std'] = np.std(dr_bootstrap)
    
    return results


def create_policy_from_bandit(bandit, deterministic: bool = True):
    """
    Create policy function from trained bandit.
    
    Args:
        bandit: Trained bandit algorithm
        deterministic: If True, return one-hot for best action; else softmax
        
    Returns:
        Policy function that takes context and returns action probabilities
    """
    def policy(context: np.ndarray) -> np.ndarray:
        if deterministic:
            # Deterministic: select best action
            action = bandit.select_action(context)
            probs = np.zeros(bandit.n_actions)
            probs[action] = 1.0
            return probs
        else:
            # Stochastic: softmax over action values
            values = bandit.get_action_values(context)
            exp_values = np.exp(values - values.max())
            probs = exp_values / exp_values.sum()
            return probs
    
    return policy
