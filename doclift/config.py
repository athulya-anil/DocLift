"""
Configuration classes for DocLift system components.
"""

from dataclasses import dataclass, field
from typing import List, Literal


@dataclass
class FeatureConfig:
    """Configuration for context features."""
    
    # Feature dimensions
    n_user_features: int = 5  # device, session_count, user_segment, etc.
    n_doc_features: int = 4   # doc_type, length, complexity, etc.
    n_behavioral_features: int = 3  # scroll_depth, time_on_page, referrer
    n_temporal_features: int = 2  # time_of_day, day_of_week
    
    @property
    def total_features(self) -> int:
        return (self.n_user_features + self.n_doc_features + 
                self.n_behavioral_features + self.n_temporal_features)


@dataclass
class ActionConfig:
    """Configuration for action space."""
    
    actions: List[str] = field(default_factory=lambda: [
        "show_summary",
        "highlight_sections", 
        "reorder_content",
        "add_cta",
        "increase_font",
        "control"
    ])
    
    @property
    def n_actions(self) -> int:
        return len(self.actions)
    
    def get_action_id(self, action_name: str) -> int:
        """Get numeric ID for action name."""
        return self.actions.index(action_name)


@dataclass
class SimulatorConfig:
    """Configuration for document simulator."""
    
    # Ground truth uplift parameters
    uplift_noise_std: float = 0.1
    baseline_mean: float = 0.3  # Base conversion rate
    baseline_std: float = 0.15
    
    # Behavior policy
    behavior_policy_type: Literal["epsilon_greedy", "softmax"] = "epsilon_greedy"
    epsilon: float = 0.3  # For epsilon-greedy
    temperature: float = 1.0  # For softmax
    
    # Reward stochasticity
    reward_noise: float = 0.05
    
    # Feature generation
    feature_config: FeatureConfig = field(default_factory=FeatureConfig)
    action_config: ActionConfig = field(default_factory=ActionConfig)


@dataclass
class UpliftModelConfig:
    """Configuration for uplift models (T-learner, X-learner)."""
    
    # Base learner type
    base_learner: Literal["xgboost", "lightgbm", "random_forest"] = "xgboost"
    
    # Model hyperparameters
    n_estimators: int = 100
    max_depth: int = 6
    learning_rate: float = 0.1
    min_samples_leaf: int = 20
    
    # Cross-validation
    cv_folds: int = 5
    
    # Propensity model (for X-learner)
    propensity_clip: float = 0.05  # Clip propensity scores to [clip, 1-clip]


@dataclass
class BanditConfig:
    """Configuration for contextual bandit algorithms."""
    
    # LinUCB parameters
    linucb_alpha: float = 1.0  # Exploration parameter
    linucb_lambda: float = 1.0  # Ridge regularization
    
    # Thompson Sampling parameters
    ts_prior_mean: float = 0.0
    ts_prior_std: float = 1.0
    ts_noise_std: float = 0.1
    
    # Uplift-informed initialization
    use_uplift_init: bool = True
    uplift_init_weight: float = 0.5  # How much to trust offline estimates
    
    # Feature configuration
    feature_config: FeatureConfig = field(default_factory=FeatureConfig)
    action_config: ActionConfig = field(default_factory=ActionConfig)


@dataclass
class EvaluationConfig:
    """Configuration for evaluation and metrics."""
    
    # Offline evaluation
    n_bootstrap: int = 100  # For confidence intervals
    ips_clip: float = 10.0  # Clip importance weights
    
    # Online evaluation
    n_rounds: int = 5000  # Number of online interactions
    eval_frequency: int = 100  # How often to compute metrics
    
    # Plotting
    plot_style: str = "seaborn-v0_8-darkgrid"
    figure_size: tuple = (12, 8)
    save_plots: bool = True
    plot_dir: str = "results/plots"


@dataclass
class ExperimentConfig:
    """Master configuration for full experiment."""
    
    # Data generation
    n_logged_samples: int = 10000  # Offline training data
    n_test_samples: int = 2000     # Held-out test set
    
    # Random seed
    random_seed: int = 42
    
    # Component configs
    simulator: SimulatorConfig = field(default_factory=SimulatorConfig)
    uplift_model: UpliftModelConfig = field(default_factory=UpliftModelConfig)
    bandit: BanditConfig = field(default_factory=BanditConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    # Output
    results_dir: str = "results"
    save_models: bool = True
    verbose: bool = True
