# DocLift: Causal Personalization & Contextual Bandit System

**Optimize product page UX actions using causal uplift modeling + online reinforcement learning.**

DocLift combines offline causal inference with online contextual bandits to personalize product page experiences. The system learns which UX interventions (summaries, highlights, CTAs, etc.) work best for different users and pages.

---

## 🎯 Overview

**Problem**: How do we personalize product page UX to maximize engagement?

**Solution**: 
1. **Offline Phase**: Use causal uplift models (T-learner, X-learner) to estimate heterogeneous treatment effects from logged data
2. **Online Phase**: Deploy contextual bandits (LinUCB, Thompson Sampling) that balance exploration and exploitation
3. **Uplift-Informed Initialization**: Warm-start bandits with offline estimates to reduce cold-start exploration cost

---

## 🏗️ Architecture

```
DocLift/
├── doclift/
│   ├── simulator.py          # Synthetic environment with ground-truth uplift
│   ├── uplift_models.py      # T-learner & X-learner for CATE estimation
│   ├── bandits.py            # LinUCB & Thompson Sampling
│   ├── baselines.py          # Random, Oracle, ε-greedy policies
│   ├── offline_evaluation.py # IPS & Doubly Robust estimators
│   ├── evaluation_metrics.py # Qini curves, AUUC
│   ├── plotting.py           # Visualization utilities
│   ├── config.py             # Configuration dataclasses
│   └── utils.py              # Helper functions
├── main.py                   # End-to-end pipeline
├── requirements.txt          # Dependencies
└── README.md                 # This file
```

---

## 🚀 Quick Start

### Installation

```bash
# Clone or navigate to the project directory
cd DocLift

# Install dependencies
pip install -r requirements.txt
```

### Run Full Experiment

```bash
python main.py
```

This will:
1. Generate 10,000 logged interactions from the simulator
2. Train T-learner and X-learner on logged data
3. Evaluate uplift models (Qini curves, AUUC, correlation with ground truth)
4. Run online experiments with 8 policies over 5,000 rounds
5. Generate plots and summary statistics in `results/`

**Expected runtime**: ~2-5 minutes on a modern laptop

---

## 📊 Methodology

### Causal Uplift Modeling

**Goal**: Estimate heterogeneous treatment effects τ(x, a) = E[Y(a) | X=x] - E[Y(control) | X=x]

**Algorithms**:
- **T-learner**: Train separate models for each action, estimate uplift as difference
- **X-learner**: Advanced meta-learner with propensity weighting for imbalanced groups

**Evaluation**:
- **Qini curves**: Cumulative uplift vs. targeting depth
- **AUUC**: Area under uplift curve
- **Correlation with ground truth** (simulation only)

### Contextual Bandits

**Goal**: Maximize cumulative reward through sequential action selection

**Algorithms**:
- **LinUCB**: Linear model with upper confidence bound exploration
-   UCB(x,a) = θ̂ₐᵀx + α√(xᵀAₐ⁻¹x)
-   Theoretical regret: O(√T)
  
- **Thompson Sampling**: Bayesian posterior sampling
-   Sample θ̃ₐ ~ N(μₐ, Σₐ), choose argmax θ̃ₐᵀx
-   Probability matching: explores proportional to P(a is optimal)

**Exploration-Exploitation Tradeoff**:
- LinUCB: α parameter controls exploration intensity
- Thompson Sampling: Automatic via posterior uncertainty
- Uplift-informed initialization: Use offline estimates to warm-start priors

### Offline Policy Evaluation

**IPS (Inverse Propensity Scoring)**:
- V̂ᴵᴾˢ(π) = (1/n) Σ [π(a|x)/π₀(a|x)] · r
- Unbiased but high variance

**Doubly Robust**:
- V̂ᴰᴿ(π) = (1/n) Σ [μ̂(x,π(x)) + w(r - μ̂(x,a))]
- Unbiased if either model or propensities are correct
- Lower variance than pure IPS

---

## 📈 Metrics

### Online Learning
- **Cumulative Reward**: Total reward accumulated over time
- **Regret**: Gap between optimal and actual reward (simulation only)
- **Learning Curves**: Moving average reward over time

### Uplift Models
- **Qini Coefficient**: Area under Qini curve
- **AUUC**: Area under uplift curve
- **Pearson/Spearman Correlation**: With ground truth (simulation only)
- **Top-k Accuracy**: Overlap with true top-k highest uplift users

---

## ⚙️ Configuration

Edit `doclift/config.py` to customize:

```python
# Simulator
behavior_policy_type: "epsilon_greedy" | "softmax"
epsilon: 0.3  # Exploration rate for logged data

# Uplift Models
base_learner: "xgboost" | "lightgbm" | "random_forest"
n_estimators: 100
max_depth: 6

# Bandits
linucb_alpha: 1.0  # Exploration parameter
use_uplift_init: True  # Warm-start with offline estimates

# Evaluation
n_logged_samples: 10000  # Offline training data
n_rounds: 5000  # Online learning rounds
```

---

## 📋 Context & Actions

### Context Features (x)
- **User**: device type, session count, user segment
- **Page/Product**: category, price range, description length
- **Behavioral**: scroll depth, time-on-page, referrer
- **Temporal**: time of day, day of week

### Actions (a)
1. Show summary at top
2. Highlight key sections
3. Reorder content (most important first)
4. Add prominent CTA
5. Increase font size
6. Control (no intervention)

### Reward (r)
Binary engagement: 1 if user completes desired action (e.g., add to cart, sign up), 0 otherwise

---

## 🔬 Causal Assumptions

**CRITICAL**: This implementation makes strong causal assumptions:

1. **Unconfoundedness**: All confounders are observed in context x
   - In reality, there may be hidden confounders (e.g., user intent)
   
2. **Overlap**: All actions have non-zero probability under behavior policy
   - Violated if some actions are never tried for certain contexts
   
3. **SUTVA**: No interference between users
   - Violated if users influence each other (e.g., social effects)

**⚠️ These assumptions hold in simulation but may not in production!**

---

## 📊 Results Interpretation

### Simulated A/B Lift
The system reports "simulated A/B lift" comparing best bandit vs. random baseline. This is based on synthetic data with known ground truth.

**Real-world deployment requires**:
- Proper A/B testing infrastructure
- Statistical significance testing
- Long-term metric tracking (not just immediate engagement)
- Guardrail metrics (e.g., user satisfaction, retention)

### Expected Performance
In simulation with default config:
- **LinUCB/Thompson Sampling**: ~90-95% of oracle reward after 5000 rounds
- **Uplift-informed bandits**: 10-20% faster convergence than cold-start
- **ε-greedy**: ~70-80% of oracle (linear regret)
- **Random**: ~50-60% of oracle

---

## 🎓 Limitations

1. **Simulation vs. Reality**: Ground truth is known in simulation, not in real world
2. **Linear Models**: Bandits assume linear reward function (can be extended to neural bandits)
3. **Stationary Environment**: Assumes user preferences don't change over time
4. **Context-Free Baselines**: Simple ε-greedy doesn't use context features
5. **Binary Rewards**: Real engagement may be continuous or multi-dimensional
6. **No Long-Term Effects**: Treats each interaction as independent (no user state)

---

## 🔧 Extending the System

### Add New Actions
Edit `doclift/config.py`:
```python
actions: List[str] = [
    "show_summary",
    "highlight_sections",
    "your_new_action",  # Add here
    "control"
]
```

### Custom Uplift Function
Edit `doclift/simulator.py`:
```python
def compute_uplift(self, x: np.ndarray, action: int) -> float:
    # Your custom heterogeneous treatment effect
    return custom_function(x, action)
```

### Neural Bandits
Replace linear models in `bandits.py` with neural networks (e.g., using PyTorch)

### Multi-Armed Bandits
Remove context features, simplify to action-only selection

---

## 📚 References

### Causal Inference
- Künzel et al. (2019). "Metalearners for estimating heterogeneous treatment effects using machine learning"
- Gutierrez & Gérardy (2017). "Causal Inference and Uplift Modelling: A Review of the Literature"

### Contextual Bandits
- Li et al. (2010). "A Contextual-Bandit Approach to Personalized News Article Recommendation" (LinUCB)
- Agrawal & Goyal (2013). "Thompson Sampling for Contextual Bandits with Linear Payoffs"
- Dudík et al. (2014). "Doubly Robust Policy Evaluation and Optimization"

### Applications
- Hill (2011). "Bayesian Nonparametric Modeling for Causal Inference"
- Bottou et al. (2013). "Counterfactual Reasoning and Learning Systems"

---

## 🤝 Contributing

This is a research/educational implementation. Suggestions for improvements:
- Add neural network base learners
- Implement contextual Thompson Sampling with Gaussian processes
- Add multi-objective optimization (e.g., engagement + revenue)
- Implement batch learning from bandit feedback
- Add non-stationary environment simulation

---

## 📄 License

MIT License - feel free to use for research and education.

---

## 🙏 Acknowledgments

Built as a demonstration of causal inference + reinforcement learning for personalization. Inspired by industry applications at Netflix, Spotify, LinkedIn, and academic research in causal ML.

**Note**: This is a simulation framework. Production deployment requires careful consideration of causal assumptions, A/B testing, and long-term metrics.
