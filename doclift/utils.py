"""
Utility functions for DocLift system.
"""

import numpy as np
from typing import Dict, Tuple
from sklearn.model_selection import train_test_split


def create_treatment_indicator(actions: np.ndarray, treatment_action: int) -> np.ndarray:
    """
    Create binary treatment indicator for a specific action vs. control.
    
    Args:
        actions: Array of action IDs
        treatment_action: Action to treat as "treatment" (others are control)
        
    Returns:
        Binary array (1 = treatment, 0 = control)
    """
    return (actions == treatment_action).astype(int)


def split_by_treatment(contexts: np.ndarray, actions: np.ndarray, 
                       rewards: np.ndarray, treatment_action: int,
                       control_action: int) -> Tuple[np.ndarray, ...]:
    """
    Split data into treatment and control groups for a specific action.
    
    Args:
        contexts: Feature matrix (n_samples, n_features)
        actions: Action array (n_samples,)
        rewards: Reward array (n_samples,)
        treatment_action: Action ID for treatment group
        control_action: Action ID for control group
        
    Returns:
        X_treatment, y_treatment, X_control, y_control
    """
    treatment_mask = actions == treatment_action
    control_mask = actions == control_action
    
    X_treatment = contexts[treatment_mask]
    y_treatment = rewards[treatment_mask]
    
    X_control = contexts[control_mask]
    y_control = rewards[control_mask]
    
    return X_treatment, y_treatment, X_control, y_control


def estimate_propensity_scores(contexts: np.ndarray, actions: np.ndarray,
                               n_actions: int) -> np.ndarray:
    """
    Estimate propensity scores P(a|x) using logistic regression.
    
    Args:
        contexts: Feature matrix
        actions: Action array
        n_actions: Total number of actions
        
    Returns:
        Propensity scores (n_samples,)
    """
    from sklearn.linear_model import LogisticRegression
    
    # Fit multinomial logistic regression
    prop_model = LogisticRegression(multi_class='multinomial', max_iter=1000)
    prop_model.fit(contexts, actions)
    
    # Get predicted probabilities
    prop_probs = prop_model.predict_proba(contexts)
    
    # Extract propensity for observed action
    propensities = prop_probs[np.arange(len(actions)), actions]
    
    return propensities


def clip_propensities(propensities: np.ndarray, clip_min: float = 0.01,
                     clip_max: float = 0.99) -> np.ndarray:
    """
    Clip propensity scores to avoid extreme importance weights.
    
    Args:
        propensities: Propensity scores
        clip_min: Minimum allowed value
        clip_max: Maximum allowed value
        
    Returns:
        Clipped propensities
    """
    return np.clip(propensities, clip_min, clip_max)


def compute_importance_weights(target_probs: np.ndarray, 
                               behavior_probs: np.ndarray,
                               clip_max: float = 10.0) -> np.ndarray:
    """
    Compute importance sampling weights for offline policy evaluation.
    
    Args:
        target_probs: Probabilities under target policy π(a|x)
        behavior_probs: Probabilities under behavior policy π₀(a|x)
        clip_max: Maximum weight (for variance reduction)
        
    Returns:
        Importance weights
    """
    weights = target_probs / behavior_probs
    return np.clip(weights, 0, clip_max)


def bootstrap_confidence_interval(data: np.ndarray, statistic_fn,
                                  n_bootstrap: int = 1000,
                                  confidence: float = 0.95,
                                  seed: int = 42) -> Tuple[float, float, float]:
    """
    Compute bootstrap confidence interval for a statistic.
    
    Args:
        data: Input data
        statistic_fn: Function to compute statistic (e.g., np.mean)
        n_bootstrap: Number of bootstrap samples
        confidence: Confidence level (e.g., 0.95 for 95% CI)
        seed: Random seed
        
    Returns:
        (point_estimate, lower_bound, upper_bound)
    """
    rng = np.random.RandomState(seed)
    
    # Compute point estimate
    point_estimate = statistic_fn(data)
    
    # Bootstrap resampling
    bootstrap_stats = []
    n = len(data)
    
    for _ in range(n_bootstrap):
        sample = rng.choice(data, size=n, replace=True)
        bootstrap_stats.append(statistic_fn(sample))
    
    bootstrap_stats = np.array(bootstrap_stats)
    
    # Compute percentile confidence interval
    alpha = 1 - confidence
    lower = np.percentile(bootstrap_stats, 100 * alpha / 2)
    upper = np.percentile(bootstrap_stats, 100 * (1 - alpha / 2))
    
    return point_estimate, lower, upper


def safe_divide(numerator: np.ndarray, denominator: np.ndarray,
               fill_value: float = 0.0) -> np.ndarray:
    """
    Safely divide arrays, replacing inf/nan with fill_value.
    
    Args:
        numerator: Numerator array
        denominator: Denominator array
        fill_value: Value to use for invalid divisions
        
    Returns:
        Result of division
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        result = numerator / denominator
        result[~np.isfinite(result)] = fill_value
    return result


def standardize_features(X: np.ndarray, mean: np.ndarray = None,
                        std: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Standardize features to zero mean and unit variance.
    
    Args:
        X: Feature matrix
        mean: Pre-computed mean (if None, compute from X)
        std: Pre-computed std (if None, compute from X)
        
    Returns:
        (X_standardized, mean, std)
    """
    if mean is None:
        mean = X.mean(axis=0)
    if std is None:
        std = X.std(axis=0)
        std[std == 0] = 1.0  # Avoid division by zero
    
    X_standardized = (X - mean) / std
    
    return X_standardized, mean, std


def create_train_test_split(data: Dict[str, np.ndarray], test_size: float = 0.2,
                            seed: int = 42) -> Tuple[Dict, Dict]:
    """
    Split logged data into train and test sets.
    
    Args:
        data: Dictionary with contexts, actions, rewards, etc.
        test_size: Fraction for test set
        seed: Random seed
        
    Returns:
        (train_data, test_data) dictionaries
    """
    n_samples = len(data['contexts'])
    indices = np.arange(n_samples)
    
    train_idx, test_idx = train_test_split(indices, test_size=test_size, 
                                           random_state=seed)
    
    train_data = {k: v[train_idx] for k, v in data.items()}
    test_data = {k: v[test_idx] for k, v in data.items()}
    
    return train_data, test_data
