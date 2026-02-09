"""
Causal uplift modeling using meta-learners (T-learner and X-learner).

These models estimate CATE (Conditional Average Treatment Effect):
    τ(x, a) = E[Y(a) | X=x] - E[Y(control) | X=x]

Key assumptions:
- Unconfoundedness: (Y(0), Y(1)) ⊥ A | X
- Overlap: 0 < P(A=a|X=x) < 1 for all x, a
- SUTVA: No interference between units
"""

import numpy as np
from typing import Dict, Optional, Literal
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score

from .config import UpliftModelConfig
from .utils import split_by_treatment, clip_propensities, estimate_propensity_scores


class BaseUpliftModel:
    """Base class for uplift models."""
    
    def __init__(self, config: UpliftModelConfig, n_actions: int):
        self.config = config
        self.n_actions = n_actions
        self.control_action = n_actions - 1  # Assume last action is control
        
    def _create_base_learner(self):
        """Create base learner model based on config."""
        if self.config.base_learner == "random_forest":
            return RandomForestRegressor(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                min_samples_leaf=self.config.min_samples_leaf,
                random_state=42
            )
        elif self.config.base_learner == "gradient_boosting":
            return GradientBoostingRegressor(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                learning_rate=self.config.learning_rate,
                min_samples_leaf=self.config.min_samples_leaf,
                random_state=42
            )
        elif self.config.base_learner == "xgboost":
            try:
                import xgboost as xgb
                return xgb.XGBRegressor(
                    n_estimators=self.config.n_estimators,
                    max_depth=self.config.max_depth,
                    learning_rate=self.config.learning_rate,
                    min_child_weight=self.config.min_samples_leaf,
                    random_state=42
                )
            except ImportError:
                print("XGBoost not available, falling back to GradientBoosting")
                return self._create_base_learner_fallback()
        elif self.config.base_learner == "lightgbm":
            try:
                import lightgbm as lgb
                return lgb.LGBMRegressor(
                    n_estimators=self.config.n_estimators,
                    max_depth=self.config.max_depth,
                    learning_rate=self.config.learning_rate,
                    min_child_samples=self.config.min_samples_leaf,
                    random_state=42
                )
            except ImportError:
                print("LightGBM not available, falling back to GradientBoosting")
                return self._create_base_learner_fallback()
        else:
            raise ValueError(f"Unknown base learner: {self.config.base_learner}")
    
    def _create_base_learner_fallback(self):
        """Fallback to GradientBoosting if preferred learner unavailable."""
        return GradientBoostingRegressor(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            learning_rate=self.config.learning_rate,
            min_samples_leaf=self.config.min_samples_leaf,
            random_state=42
        )
    
    def fit(self, contexts: np.ndarray, actions: np.ndarray, rewards: np.ndarray):
        """Fit the uplift model."""
        raise NotImplementedError
    
    def predict_uplift(self, contexts: np.ndarray, action: int) -> np.ndarray:
        """Predict uplift for given contexts and action."""
        raise NotImplementedError
    
    def predict_all_uplifts(self, contexts: np.ndarray) -> np.ndarray:
        """Predict uplift for all actions."""
        uplifts = np.zeros((len(contexts), self.n_actions))
        for a in range(self.n_actions):
            uplifts[:, a] = self.predict_uplift(contexts, a)
        return uplifts


class TLearner(BaseUpliftModel):
    """
    T-learner: Two-model approach for CATE estimation.
    
    Algorithm:
    1. Train μ₀(x) on control group: E[Y | X=x, A=0]
    2. Train μ₁(x) on treatment group: E[Y | X=x, A=1]
    3. Estimate CATE: τ̂(x) = μ₁(x) - μ₀(x)
    
    Advantages:
    - Simple and intuitive
    - Flexible (no assumptions on treatment effect form)
    - Works well with strong base learners
    
    Disadvantages:
    - Requires sufficient data in both groups
    - Doesn't account for propensity scores
    - Can be unstable with imbalanced groups
    """
    
    def __init__(self, config: UpliftModelConfig, n_actions: int):
        super().__init__(config, n_actions)
        
        # One model per action (to estimate E[Y|X, A=a])
        self.response_models = {}
        
    def fit(self, contexts: np.ndarray, actions: np.ndarray, rewards: np.ndarray):
        """
        Fit separate response models for each action.
        
        Args:
            contexts: Feature matrix (n_samples, n_features)
            actions: Action array (n_samples,)
            rewards: Reward array (n_samples,)
        """
        print(f"Training T-learner with {self.config.base_learner}...")
        
        for action in range(self.n_actions):
            # Get data for this action
            action_mask = actions == action
            X_action = contexts[action_mask]
            y_action = rewards[action_mask]
            
            if len(X_action) < 10:
                print(f"Warning: Only {len(X_action)} samples for action {action}")
                continue
            
            # Train response model μₐ(x)
            model = self._create_base_learner()
            model.fit(X_action, y_action)
            
            # Cross-validation score (optional, for diagnostics)
            if len(X_action) >= self.config.cv_folds:
                cv_score = cross_val_score(model, X_action, y_action, 
                                          cv=self.config.cv_folds, 
                                          scoring='neg_mean_squared_error').mean()
                print(f"  Action {action}: {len(X_action)} samples, CV MSE: {-cv_score:.4f}")
            
            self.response_models[action] = model
        
        print("T-learner training complete.")
    
    def predict_uplift(self, contexts: np.ndarray, action: int) -> np.ndarray:
        """
        Predict uplift τ̂(x, a) = μₐ(x) - μ_control(x).
        
        Args:
            contexts: Feature matrix (n_samples, n_features)
            action: Action ID
            
        Returns:
            Predicted uplift (n_samples,)
        """
        if action not in self.response_models:
            return np.zeros(len(contexts))
        
        if self.control_action not in self.response_models:
            # If no control model, return raw response
            return self.response_models[action].predict(contexts)
        
        # CATE = E[Y|X,A=a] - E[Y|X,A=control]
        treatment_response = self.response_models[action].predict(contexts)
        control_response = self.response_models[self.control_action].predict(contexts)
        
        return treatment_response - control_response


class XLearner(BaseUpliftModel):
    """
    X-learner: Advanced meta-learner with propensity weighting.
    
    Algorithm:
    1. Stage 1: Train μ₀(x) and μ₁(x) on respective groups
    2. Stage 2: Impute individual treatment effects
        - For treated: D₁ = Y₁ - μ₀(X₁)
        - For control: D₀ = μ₁(X₀) - Y₀
    3. Stage 3: Train τ₁(x) on D₁ and τ₀(x) on D₀
    4. Combine: τ̂(x) = g(x)τ₀(x) + (1-g(x))τ₁(x)
        where g(x) = P(A=1|X=x) is the propensity score
    
    Advantages:
    - More efficient with imbalanced treatment groups
    - Uses propensity scores for optimal weighting
    - Often better than T-learner in practice
    
    Disadvantages:
    - More complex
    - Requires propensity estimation
    - Can be sensitive to propensity model misspecification
    """
    
    def __init__(self, config: UpliftModelConfig, n_actions: int):
        super().__init__(config, n_actions)
        
        # Stage 1: Response models
        self.response_models = {}
        
        # Stage 3: Uplift models (one per action)
        self.uplift_models = {}
        
        # Propensity scores (for weighting)
        self.propensity_model = None
    
    def fit(self, contexts: np.ndarray, actions: np.ndarray, rewards: np.ndarray):
        """
        Fit X-learner in three stages.
        
        Args:
            contexts: Feature matrix
            actions: Action array
            rewards: Reward array
        """
        print(f"Training X-learner with {self.config.base_learner}...")
        
        # Estimate propensity scores
        print("  Estimating propensity scores...")
        propensities = estimate_propensity_scores(contexts, actions, self.n_actions)
        propensities = clip_propensities(propensities, self.config.propensity_clip)
        
        # Stage 1: Train response models for each action
        print("  Stage 1: Training response models...")
        for action in range(self.n_actions):
            action_mask = actions == action
            X_action = contexts[action_mask]
            y_action = rewards[action_mask]
            
            if len(X_action) < 10:
                continue
            
            model = self._create_base_learner()
            model.fit(X_action, y_action)
            self.response_models[action] = model
        
        # Stage 2 & 3: For each treatment action, impute effects and train uplift model
        print("  Stage 2-3: Imputing effects and training uplift models...")
        for action in range(self.n_actions):
            if action == self.control_action:
                continue  # Skip control
            
            if action not in self.response_models or self.control_action not in self.response_models:
                continue
            
            # Split into treatment and control
            treatment_mask = actions == action
            control_mask = actions == self.control_action
            
            X_treatment = contexts[treatment_mask]
            y_treatment = rewards[treatment_mask]
            
            X_control = contexts[control_mask]
            y_control = rewards[control_mask]
            
            if len(X_treatment) < 10 or len(X_control) < 10:
                continue
            
            # Stage 2: Impute individual treatment effects
            # For treated: D₁ = Y₁ - μ₀(X₁)
            mu0_on_treatment = self.response_models[self.control_action].predict(X_treatment)
            D1 = y_treatment - mu0_on_treatment
            
            # For control: D₀ = μ₁(X₀) - Y₀
            mu1_on_control = self.response_models[action].predict(X_control)
            D0 = mu1_on_control - y_control
            
            # Stage 3: Train uplift models on imputed effects
            # Combine both groups (with propensity weighting)
            X_combined = np.vstack([X_treatment, X_control])
            D_combined = np.concatenate([D1, D0])
            
            # Propensity weights (optional: weight by inverse propensity)
            # For simplicity, we use equal weights here
            # In full X-learner, you'd weight by g(x) and 1-g(x)
            
            uplift_model = self._create_base_learner()
            uplift_model.fit(X_combined, D_combined)
            
            self.uplift_models[action] = uplift_model
            
            print(f"  Action {action}: {len(X_treatment)} treatment, {len(X_control)} control")
        
        print("X-learner training complete.")
    
    def predict_uplift(self, contexts: np.ndarray, action: int) -> np.ndarray:
        """
        Predict uplift using trained uplift model.
        
        Args:
            contexts: Feature matrix
            action: Action ID
            
        Returns:
            Predicted uplift
        """
        if action == self.control_action:
            return np.zeros(len(contexts))
        
        if action not in self.uplift_models:
            # Fallback to T-learner style if uplift model not available
            if action in self.response_models and self.control_action in self.response_models:
                treatment_response = self.response_models[action].predict(contexts)
                control_response = self.response_models[self.control_action].predict(contexts)
                return treatment_response - control_response
            else:
                return np.zeros(len(contexts))
        
        # Use trained uplift model
        return self.uplift_models[action].predict(contexts)
