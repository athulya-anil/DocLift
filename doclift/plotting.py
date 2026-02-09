"""
Plotting utilities for visualizing results.

Creates plots for:
- Cumulative reward over time
- Regret curves
- Uplift curves and Qini curves
- Action selection heatmaps
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional
import os

from .config import EvaluationConfig


def setup_plot_style(config: EvaluationConfig):
    """Set up matplotlib style."""
    try:
        plt.style.use(config.plot_style)
    except:
        plt.style.use('seaborn-v0_8-darkgrid')
    
    sns.set_palette("husl")


def plot_cumulative_reward(results: Dict[str, Dict], config: EvaluationConfig,
                          save_path: Optional[str] = None):
    """
    Plot cumulative reward over time for different algorithms.
    
    Args:
        results: Dictionary mapping algorithm name to results dict
        config: Evaluation configuration
        save_path: Optional path to save figure
    """
    setup_plot_style(config)
    
    fig, ax = plt.subplots(figsize=config.figure_size)
    
    for name, result in results.items():
        cumulative_rewards = np.cumsum(result['rewards'])
        rounds = np.arange(len(cumulative_rewards))
        ax.plot(rounds, cumulative_rewards, label=name, linewidth=2, alpha=0.8)
    
    ax.set_xlabel('Round', fontsize=12)
    ax.set_ylabel('Cumulative Reward', fontsize=12)
    ax.set_title('Cumulative Reward Over Time', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved cumulative reward plot to {save_path}")
    
    plt.close()


def plot_regret(results: Dict[str, Dict], config: EvaluationConfig,
               save_path: Optional[str] = None):
    """
    Plot regret curves (cumulative suboptimality).
    
    Args:
        results: Dictionary mapping algorithm name to results dict
        config: Evaluation configuration
        save_path: Optional path to save figure
    """
    setup_plot_style(config)
    
    fig, ax = plt.subplots(figsize=config.figure_size)
    
    for name, result in results.items():
        if 'regret' in result:
            cumulative_regret = np.cumsum(result['regret'])
            rounds = np.arange(len(cumulative_regret))
            ax.plot(rounds, cumulative_regret, label=name, linewidth=2, alpha=0.8)
    
    ax.set_xlabel('Round', fontsize=12)
    ax.set_ylabel('Cumulative Regret', fontsize=12)
    ax.set_title('Regret Over Time (Lower is Better)', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved regret plot to {save_path}")
    
    plt.close()


def plot_uplift_curves(fraction: np.ndarray, uplifts: Dict[str, np.ndarray],
                      config: EvaluationConfig, save_path: Optional[str] = None):
    """
    Plot uplift curves for different models.
    
    Args:
        fraction: Targeting fraction (0 to 1)
        uplifts: Dictionary mapping model name to uplift values
        config: Evaluation configuration
        save_path: Optional path to save figure
    """
    setup_plot_style(config)
    
    fig, ax = plt.subplots(figsize=config.figure_size)
    
    for name, uplift in uplifts.items():
        ax.plot(fraction, uplift, label=name, linewidth=2, alpha=0.8)
    
    # Add random baseline (diagonal)
    ax.plot([0, 1], [0, 0], 'k--', label='Random', alpha=0.5)
    
    ax.set_xlabel('Fraction Targeted', fontsize=12)
    ax.set_ylabel('Cumulative Uplift', fontsize=12)
    ax.set_title('Uplift Curves', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved uplift curves to {save_path}")
    
    plt.close()


def plot_qini_curves(fraction: np.ndarray, qini_values: Dict[str, np.ndarray],
                    config: EvaluationConfig, save_path: Optional[str] = None):
    """
    Plot Qini curves for different models.
    
    Args:
        fraction: Targeting fraction
        qini_values: Dictionary mapping model name to Qini values
        config: Evaluation configuration
        save_path: Optional path to save figure
    """
    setup_plot_style(config)
    
    fig, ax = plt.subplots(figsize=config.figure_size)
    
    for name, qini in qini_values.items():
        ax.plot(fraction, qini, label=name, linewidth=2, alpha=0.8)
    
    # Add random baseline
    ax.plot([0, 1], [0, 0], 'k--', label='Random', alpha=0.5)
    
    ax.set_xlabel('Fraction Targeted', fontsize=12)
    ax.set_ylabel('Qini Coefficient', fontsize=12)
    ax.set_title('Qini Curves', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved Qini curves to {save_path}")
    
    plt.close()


def plot_action_distribution(results: Dict[str, Dict], action_names: List[str],
                            config: EvaluationConfig, save_path: Optional[str] = None):
    """
    Plot action selection distribution for different algorithms.
    
    Args:
        results: Dictionary mapping algorithm name to results dict
        action_names: List of action names
        config: Evaluation configuration
        save_path: Optional path to save figure
    """
    setup_plot_style(config)
    
    n_algorithms = len(results)
    fig, axes = plt.subplots(1, n_algorithms, figsize=(5 * n_algorithms, 5))
    
    if n_algorithms == 1:
        axes = [axes]
    
    for ax, (name, result) in zip(axes, results.items()):
        if 'actions' in result:
            actions = result['actions']
            action_counts = np.bincount(actions, minlength=len(action_names))
            action_freq = action_counts / action_counts.sum()
            
            ax.bar(range(len(action_names)), action_freq, alpha=0.7)
            ax.set_xticks(range(len(action_names)))
            ax.set_xticklabels(action_names, rotation=45, ha='right')
            ax.set_ylabel('Frequency', fontsize=10)
            ax.set_title(f'{name}\nAction Distribution', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved action distribution plot to {save_path}")
    
    plt.close()


def plot_reward_comparison(results: Dict[str, Dict], config: EvaluationConfig,
                          save_path: Optional[str] = None):
    """
    Bar plot comparing average reward across algorithms.
    
    Args:
        results: Dictionary mapping algorithm name to results dict
        config: Evaluation configuration
        save_path: Optional path to save figure
    """
    setup_plot_style(config)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    names = list(results.keys())
    avg_rewards = [np.mean(result['rewards']) for result in results.values()]
    std_rewards = [np.std(result['rewards']) / np.sqrt(len(result['rewards'])) 
                   for result in results.values()]
    
    x = np.arange(len(names))
    bars = ax.bar(x, avg_rewards, yerr=std_rewards, capsize=5, alpha=0.7)
    
    # Color bars
    colors = sns.color_palette("husl", len(names))
    for bar, color in zip(bars, colors):
        bar.set_color(color)
    
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right')
    ax.set_ylabel('Average Reward', fontsize=12)
    ax.set_title('Average Reward Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (avg, std) in enumerate(zip(avg_rewards, std_rewards)):
        ax.text(i, avg + std, f'{avg:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved reward comparison plot to {save_path}")
    
    plt.close()


def plot_learning_curves(results: Dict[str, Dict], window: int = 100,
                        config: Optional[EvaluationConfig] = None,
                        save_path: Optional[str] = None):
    """
    Plot moving average reward (learning curves).
    
    Args:
        results: Dictionary mapping algorithm name to results dict
        window: Window size for moving average
        config: Evaluation configuration
        save_path: Optional path to save figure
    """
    if config:
        setup_plot_style(config)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for name, result in results.items():
        rewards = result['rewards']
        
        # Compute moving average
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        rounds = np.arange(window-1, len(rewards))
        
        ax.plot(rounds, moving_avg, label=name, linewidth=2, alpha=0.8)
    
    ax.set_xlabel('Round', fontsize=12)
    ax.set_ylabel(f'Moving Average Reward (window={window})', fontsize=12)
    ax.set_title('Learning Curves', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved learning curves to {save_path}")
    
    plt.close()


def create_all_plots(results: Dict[str, Dict], action_names: List[str],
                    config: EvaluationConfig, output_dir: str = "results/plots"):
    """
    Generate all plots and save to output directory.
    
    Args:
        results: Dictionary mapping algorithm name to results dict
        action_names: List of action names
        config: Evaluation configuration
        output_dir: Directory to save plots
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nGenerating plots in {output_dir}...")
    
    # Cumulative reward
    plot_cumulative_reward(results, config, 
                          os.path.join(output_dir, "cumulative_reward.png"))
    
    # Regret
    plot_regret(results, config, 
               os.path.join(output_dir, "regret.png"))
    
    # Action distribution
    plot_action_distribution(results, action_names, config,
                            os.path.join(output_dir, "action_distribution.png"))
    
    # Reward comparison
    plot_reward_comparison(results, config,
                          os.path.join(output_dir, "reward_comparison.png"))
    
    # Learning curves
    plot_learning_curves(results, window=100, config=config,
                        save_path=os.path.join(output_dir, "learning_curves.png"))
    
    print("All plots generated successfully!")
