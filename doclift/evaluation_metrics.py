"""
Evaluation metrics for uplift modeling.

Includes:
- Qini curves: Cumulative uplift vs. targeting depth
- Uplift curves: Incremental gain from targeting
- AUUC: Area Under Uplift Curve
"""

import numpy as np
from typing import Tuple, Dict
from sklearn.metrics import auc


def qini_curve(y_true: np.ndarray, uplift_pred: np.ndarray, 
               treatment: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Qini curve for uplift model evaluation.
    
    The Qini curve measures cumulative uplift as we target users
    in order of predicted uplift (highest first).
    
    Args:
        y_true: True outcomes (n_samples,)
        uplift_pred: Predicted uplift scores (n_samples,)
        treatment: Treatment indicator (1=treatment, 0=control)
        
    Returns:
        (fraction_targeted, qini_values)
    """
    # Sort by predicted uplift (descending)
    order = np.argsort(-uplift_pred)
    y_sorted = y_true[order]
    t_sorted = treatment[order]
    
    n = len(y_true)
    n_treatment = t_sorted.sum()
    n_control = n - n_treatment
    
    # Cumulative sums
    cum_y_treatment = np.cumsum(y_sorted * t_sorted)
    cum_y_control = np.cumsum(y_sorted * (1 - t_sorted))
    cum_treatment = np.cumsum(t_sorted)
    cum_control = np.cumsum(1 - t_sorted)
    
    # Qini coefficient at each depth
    # Qini(φ) = (Y_t(φ)/N_t(φ)) * N_t(φ) - (Y_c(φ)/N_c(φ)) * N_c(φ)
    #         = Y_t(φ) - Y_c(φ) * (N_t(φ) / N_c(φ))
    
    qini = np.zeros(n + 1)
    fraction = np.linspace(0, 1, n + 1)
    
    for i in range(1, n + 1):
        if cum_control[i-1] > 0:
            qini[i] = cum_y_treatment[i-1] - cum_y_control[i-1] * (cum_treatment[i-1] / cum_control[i-1])
        else:
            qini[i] = cum_y_treatment[i-1]
    
    return fraction, qini


def uplift_curve(y_true: np.ndarray, uplift_pred: np.ndarray,
                treatment: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute uplift curve (incremental gain).
    
    Args:
        y_true: True outcomes
        uplift_pred: Predicted uplift scores
        treatment: Treatment indicator
        
    Returns:
        (fraction_targeted, uplift_values)
    """
    # Sort by predicted uplift
    order = np.argsort(-uplift_pred)
    y_sorted = y_true[order]
    t_sorted = treatment[order]
    
    n = len(y_true)
    uplift = np.zeros(n + 1)
    fraction = np.linspace(0, 1, n + 1)
    
    for i in range(1, n + 1):
        # Average outcome in treatment and control groups up to depth i
        treatment_mask = t_sorted[:i] == 1
        control_mask = t_sorted[:i] == 0
        
        if treatment_mask.sum() > 0 and control_mask.sum() > 0:
            avg_treatment = y_sorted[:i][treatment_mask].mean()
            avg_control = y_sorted[:i][control_mask].mean()
            uplift[i] = avg_treatment - avg_control
        else:
            uplift[i] = 0
    
    return fraction, uplift


def auuc(y_true: np.ndarray, uplift_pred: np.ndarray, 
         treatment: np.ndarray) -> float:
    """
    Compute Area Under Uplift Curve (AUUC).
    
    Higher AUUC indicates better uplift model.
    
    Args:
        y_true: True outcomes
        uplift_pred: Predicted uplift scores
        treatment: Treatment indicator
        
    Returns:
        AUUC score
    """
    fraction, uplift = uplift_curve(y_true, uplift_pred, treatment)
    return auc(fraction, uplift)


def qini_coefficient(y_true: np.ndarray, uplift_pred: np.ndarray,
                    treatment: np.ndarray) -> float:
    """
    Compute Qini coefficient (area under Qini curve).
    
    Args:
        y_true: True outcomes
        uplift_pred: Predicted uplift scores
        treatment: Treatment indicator
        
    Returns:
        Qini coefficient
    """
    fraction, qini = qini_curve(y_true, uplift_pred, treatment)
    return auc(fraction, qini)


def evaluate_uplift_model(y_true: np.ndarray, uplift_pred: np.ndarray,
                         treatment: np.ndarray, 
                         true_uplift: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Comprehensive uplift model evaluation.
    
    Args:
        y_true: True outcomes
        uplift_pred: Predicted uplift scores
        treatment: Treatment indicator
        true_uplift: Ground truth uplift (if available, for simulation)
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Qini coefficient
    metrics['qini_coef'] = qini_coefficient(y_true, uplift_pred, treatment)
    
    # AUUC
    metrics['auuc'] = auuc(y_true, uplift_pred, treatment)
    
    # If ground truth available, compute correlation
    if true_uplift is not None:
        # Pearson correlation
        metrics['pearson_corr'] = np.corrcoef(uplift_pred, true_uplift)[0, 1]
        
        # Spearman rank correlation
        from scipy.stats import spearmanr
        metrics['spearman_corr'] = spearmanr(uplift_pred, true_uplift)[0]
        
        # MSE
        metrics['mse'] = np.mean((uplift_pred - true_uplift) ** 2)
        
        # MAE
        metrics['mae'] = np.mean(np.abs(uplift_pred - true_uplift))
    
    return metrics


def top_k_uplift_accuracy(uplift_pred: np.ndarray, true_uplift: np.ndarray,
                         k: float = 0.1) -> float:
    """
    Measure how well model identifies top-k% highest uplift users.
    
    Args:
        uplift_pred: Predicted uplift
        true_uplift: True uplift
        k: Fraction of top users to consider
        
    Returns:
        Overlap fraction (0 to 1)
    """
    n = len(uplift_pred)
    n_top = max(1, int(n * k))
    
    # Get top-k indices
    pred_top_k = set(np.argsort(-uplift_pred)[:n_top])
    true_top_k = set(np.argsort(-true_uplift)[:n_top])
    
    # Compute overlap
    overlap = len(pred_top_k & true_top_k) / n_top
    
    return overlap
