"""
Main pipeline for DocLift: Causal Personalization & Contextual Bandit System.

This script orchestrates the full experiment:
1. Generate logged data from simulator
2. Train uplift models (T-learner, X-learner)
3. Evaluate offline uplift quality
4. Run online bandit experiments
5. Compare against baselines
6. Generate plots and reports
"""

import numpy as np
import os
from typing import Dict
import json

from doclift.config import ExperimentConfig
from doclift.simulator import DocumentSimulator
from doclift.uplift_models import TLearner, XLearner
from doclift.bandits import LinUCB, ThompsonSampling
from doclift.baselines import RandomPolicy, StaticBestPolicy, EpsilonGreedyPolicy, ContextualEpsilonGreedy
from doclift.evaluation_metrics import evaluate_uplift_model, qini_curve
from doclift.offline_evaluation import evaluate_policy_offline, create_policy_from_bandit
from doclift.plotting import create_all_plots
from doclift.utils import create_train_test_split


def run_online_experiment(policy, simulator, n_rounds: int, policy_name: str):
    """
    Run online learning experiment.
    
    Args:
        policy: Bandit or baseline policy
        simulator: Document simulator
        n_rounds: Number of rounds to run
        policy_name: Name for logging
        
    Returns:
        Dictionary with results
    """
    print(f"\nRunning online experiment: {policy_name}")
    
    rewards = []
    regrets = []
    actions_taken = []
    contexts_seen = []
    
    for t in range(n_rounds):
        # Generate context
        context = simulator.generate_context()
        
        # Policy selects action
        action = policy.select_action(context)
        
        # Observe reward
        reward = simulator.generate_reward(context, action)
        
        # Update policy
        policy.update(context, action, reward)
        
        # Compute regret (only available in simulation)
        optimal_reward_prob = simulator.get_optimal_reward_prob(context)
        actual_reward_prob = simulator.compute_baseline(context) + \
                            simulator.ground_truth.compute_uplift(context, action)
        logit = np.log(actual_reward_prob / (1 - actual_reward_prob))
        actual_reward_prob = 1 / (1 + np.exp(-logit))
        
        regret = optimal_reward_prob - actual_reward_prob
        
        # Record
        rewards.append(reward)
        regrets.append(regret)
        actions_taken.append(action)
        contexts_seen.append(context)
        
        if (t + 1) % 500 == 0:
            avg_reward = np.mean(rewards[-500:])
            print(f"  Round {t+1}/{n_rounds}: Avg reward (last 500) = {avg_reward:.3f}")
    
    return {
        'rewards': np.array(rewards),
        'regret': np.array(regrets),
        'actions': np.array(actions_taken),
        'contexts': np.array(contexts_seen),
    }


def main():
    """Main experiment pipeline."""
    
    # Configuration
    config = ExperimentConfig()
    
    # Set random seed
    np.random.seed(config.random_seed)
    
    # Create results directory
    os.makedirs(config.results_dir, exist_ok=True)
    
    print("=" * 80)
    print("DocLift: Causal Personalization & Contextual Bandit System")
    print("=" * 80)
    
    # ========================================================================
    # Part 1: Generate Logged Data
    # ========================================================================
    print("\n[1/5] Generating logged data from simulator...")
    
    simulator = DocumentSimulator(config.simulator, seed=config.random_seed)
    
    # Generate training data
    logged_data = simulator.generate_logged_data(config.n_logged_samples)
    print(f"  Generated {config.n_logged_samples} logged interactions")
    
    # Split into train/test
    train_data, test_data = create_train_test_split(
        logged_data, test_size=0.2, seed=config.random_seed
    )
    print(f"  Train: {len(train_data['contexts'])} samples")
    print(f"  Test: {len(test_data['contexts'])} samples")
    
    # ========================================================================
    # Part 2: Train Uplift Models
    # ========================================================================
    print("\n[2/5] Training uplift models...")
    
    # T-learner
    print("\n--- T-Learner ---")
    t_learner = TLearner(config.uplift_model, config.simulator.action_config.n_actions)
    t_learner.fit(train_data['contexts'], train_data['actions'], train_data['rewards'])
    
    # X-learner
    print("\n--- X-Learner ---")
    x_learner = XLearner(config.uplift_model, config.simulator.action_config.n_actions)
    x_learner.fit(train_data['contexts'], train_data['actions'], train_data['rewards'])
    
    # ========================================================================
    # Part 3: Evaluate Uplift Models
    # ========================================================================
    print("\n[3/5] Evaluating uplift models...")
    
    # Predict on test set
    t_learner_uplifts = t_learner.predict_all_uplifts(test_data['contexts'])
    x_learner_uplifts = x_learner.predict_all_uplifts(test_data['contexts'])
    
    # For evaluation, we need binary treatment indicator
    # Use action 0 (show_summary) vs control as example
    treatment_action = 0
    control_action = config.simulator.action_config.n_actions - 1
    
    # Filter test data for this comparison
    test_mask = (test_data['actions'] == treatment_action) | (test_data['actions'] == control_action)
    test_contexts_binary = test_data['contexts'][test_mask]
    test_actions_binary = test_data['actions'][test_mask]
    test_rewards_binary = test_data['rewards'][test_mask]
    test_treatment = (test_actions_binary == treatment_action).astype(int)
    
    # Predicted uplifts for treatment action
    t_learner_pred = t_learner_uplifts[test_mask, treatment_action]
    x_learner_pred = x_learner_uplifts[test_mask, treatment_action]
    
    # Ground truth uplifts
    true_uplifts = test_data['true_uplifts'][test_mask, treatment_action]
    
    # Evaluate
    print("\nT-Learner Metrics:")
    t_metrics = evaluate_uplift_model(test_rewards_binary, t_learner_pred, 
                                     test_treatment, true_uplifts)
    for k, v in t_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    print("\nX-Learner Metrics:")
    x_metrics = evaluate_uplift_model(test_rewards_binary, x_learner_pred,
                                     test_treatment, true_uplifts)
    for k, v in x_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # ========================================================================
    # Part 4: Online Learning Experiments
    # ========================================================================
    print("\n[4/5] Running online learning experiments...")
    
    n_rounds = config.evaluation.n_rounds
    
    # Prepare uplift-informed initialization
    # Use average uplift across test set as feature weights
    uplift_init_t = np.zeros((config.simulator.action_config.n_actions, 
                             config.simulator.feature_config.total_features))
    uplift_init_x = np.zeros_like(uplift_init_t)
    
    # Simple initialization: use small random weights (proper init would fit linear model)
    for a in range(config.simulator.action_config.n_actions):
        uplift_init_t[a] = np.random.randn(config.simulator.feature_config.total_features) * 0.01
        uplift_init_x[a] = np.random.randn(config.simulator.feature_config.total_features) * 0.01
    
    # Initialize policies
    policies = {
        'Random': RandomPolicy(config.simulator.action_config.n_actions, seed=config.random_seed),
        'Oracle': StaticBestPolicy(config.simulator.action_config.n_actions, simulator, seed=config.random_seed),
        'ε-Greedy': EpsilonGreedyPolicy(config.simulator.action_config.n_actions, epsilon=0.1, seed=config.random_seed),
        'Contextual ε-Greedy': ContextualEpsilonGreedy(
            config.simulator.action_config.n_actions,
            config.simulator.feature_config.total_features,
            epsilon=0.1,
            seed=config.random_seed
        ),
        'LinUCB': LinUCB(config.bandit, uplift_init=None),
        'LinUCB (Uplift-Init)': LinUCB(config.bandit, uplift_init=uplift_init_t),
        'Thompson Sampling': ThompsonSampling(config.bandit, uplift_init=None),
        'Thompson Sampling (Uplift-Init)': ThompsonSampling(config.bandit, uplift_init=uplift_init_x),
    }
    
    # Run experiments
    results = {}
    for name, policy in policies.items():
        results[name] = run_online_experiment(policy, simulator, n_rounds, name)
    
    # ========================================================================
    # Part 5: Generate Plots and Reports
    # ========================================================================
    print("\n[5/5] Generating plots and reports...")
    
    # Create plots
    create_all_plots(
        results,
        config.simulator.action_config.actions,
        config.evaluation,
        output_dir=config.evaluation.plot_dir
    )
    
    # Summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    
    summary = {}
    for name, result in results.items():
        avg_reward = np.mean(result['rewards'])
        total_regret = np.sum(result['regret'])
        final_regret = np.sum(result['regret'])
        
        summary[name] = {
            'avg_reward': float(avg_reward),
            'total_regret': float(total_regret),
            'final_regret': float(final_regret),
        }
        
        print(f"\n{name}:")
        print(f"  Average Reward: {avg_reward:.4f}")
        print(f"  Total Regret: {total_regret:.2f}")
        print(f"  Final Cumulative Regret: {final_regret:.2f}")
    
    # Save summary
    summary_path = os.path.join(config.results_dir, "summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {summary_path}")
    
    # Simulated A/B Lift Report
    print("\n" + "=" * 80)
    print("SIMULATED A/B LIFT REPORT")
    print("=" * 80)
    print("\n⚠️  WARNING: These are SIMULATED results with known ground truth.")
    print("Real-world performance will differ and requires proper A/B testing.\n")
    
    # Compare best bandit vs random
    best_bandit = max(
        [(name, res) for name, res in results.items() 
         if 'LinUCB' in name or 'Thompson' in name],
        key=lambda x: np.mean(x[1]['rewards'])
    )
    
    random_reward = np.mean(results['Random']['rewards'])
    best_reward = np.mean(best_bandit[1]['rewards'])
    lift = (best_reward - random_reward) / random_reward * 100
    
    print(f"Baseline (Random): {random_reward:.4f}")
    print(f"Best Bandit ({best_bandit[0]}): {best_reward:.4f}")
    print(f"Simulated Lift: {lift:.2f}%")
    
    print("\n" + "=" * 80)
    print("Experiment complete! Check results/ directory for plots and data.")
    print("=" * 80)


if __name__ == "__main__":
    main()
