# 06 — RL Model Development

## 1. Algorithm strategy

### SAC — primary
Use Stable-Baselines3 SAC with PyTorch for continuous control. It is off-policy and supports replay-buffer reuse, making it a practical starting point for sample-efficient control research.

### PPO — comparison
Use SB3 PPO as an on-policy comparison after the SAC training and evaluation path is stable. Compare at controlled interaction budgets and disclose differences in compute.

### Extensions
- Multi-task/shared policy: train over a mixture of asset families.
- Domain randomization: vary asset parameters and operating scenarios.
- Few-shot adaptation: fine-tune a copy of the shared checkpoint on target interactions.
- Meta-RL or energy-based methods: optional extensions only after baseline evidence.

## 2. Observation and action constraints

SB3 SAC expects continuous Box action spaces. For the initial implementation:
- flatten canonical state into a fixed-size Box;
- keep feature order fixed;
- store normalization statistics with the policy;
- use a fixed-size continuous action vector;
- document action decode semantics per family.

A custom feature extractor or alternate algorithm may be considered later. Do not introduce custom policy complexity before the baseline pipeline is validated.

## 3. Training stages

1. Train rule/optimization baselines and verify feasibility.
2. Train specialist SAC per family.
3. Train shared SAC across families with family-balanced sampling.
4. Evaluate on validation scenarios.
5. Freeze candidate checkpoint.
6. Run held-out zero-shot tests.
7. Run few-shot adaptation from a checkpoint copy.
8. Compare with scratch training at matched interaction budgets.
9. Run ablations and robustness tests.
10. Package policy with manifest and evaluation report.

## 4. Illustrative SAC configuration

These are initial engineering defaults, not empirically optimal settings:

```yaml
algorithm: SAC
total_timesteps: 300000
learning_rate: 0.0003
buffer_size: 500000
learning_starts: 5000
batch_size: 256
tau: 0.005
gamma: 0.99
train_freq: 1
gradient_steps: 1
ent_coef: auto
seed: 42
eval_frequency: 10000
n_eval_episodes: 10
device: auto
```

The final config must be tuned on training/validation data and versioned.

## 5. Multi-task sampling

Avoid letting the largest family dominate the replay distribution. Record:
- family sampling probabilities;
- number of episodes/steps per family;
- per-family reward and service outcomes;
- family-conditioned evaluation;
- replay buffer composition where measurable.

Test balanced and naturally weighted sampling as an ablation if family imbalance is material.

## 6. Domain randomization

Randomize only physically meaningful parameters with documented bounds:
- capacity;
- charge/discharge efficiency;
- power limit;
- response time;
- thermal loss coefficient;
- arrival/departure distribution;
- energy request;
- price and emissions profile;
- weather and demand profile.

Do not randomize arbitrary values outside plausible engineering ranges. Keep a frozen evaluation distribution and out-of-distribution stress tests.

## 7. Checkpoint and artifact requirements

Every model artifact must include:
- weights/checkpoint;
- algorithm and policy class;
- observation/action schema version;
- normalization statistics;
- training config;
- Git commit SHA;
- DVC data/scenario version;
- W&B run and artifact references;
- random seeds;
- package lock/version;
- evaluation report;
- supported asset family/configuration;
- known limitations.

## 8. Evaluation policy

Training reward is not the model selection criterion by itself. Use fixed evaluation scenarios and a multi-dimensional scorecard. A policy can be rejected for poor service or hard constraint violations even if its scalar reward is high.
