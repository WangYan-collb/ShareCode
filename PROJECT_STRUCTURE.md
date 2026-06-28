# Project Structure And Naming Guide

This project keeps the original source layout to remain compatible with the existing PyCharm run configuration and Python imports. The old duplicated project folders have been removed. The root-level folders are now the canonical project.

## Main Entry Points

- `PPO/train_modify.py`: train the primary PPO-Transformer-MVSL controller.
- `PPO/test.py`: evaluate a trained PPO checkpoint.
- `experiments/run_paper_experiments.py`: run paper-style batches for CAV penetration, longitudinal gap, lane-count, and baseline comparisons.
- `experiments/train_baseline_agents.py`: train DDPG and TD3 comparison agents on the same MVSL environment.

## Core Control Modules

- `PPO/ppo_beta_transformer.py`: primary Transformer + Beta-distribution continuous PPO implementation.
- `PPO/PPO_clipped.py`: backward-compatible import wrapper for older scripts.
- `SUMO_ENVIRONMENT/sumo_env_two_actions.py`: primary SUMO environment for MVSL control.
- `SUMO_ENVIRONMENT/control_utils.py`: action mapping, congestion detection, and helper functions.
- `SUMO_ENVIRONMENT/moving_bottleneck.py`: proactive CAV moving-bottleneck formation and fallback control logic.
- `SUMO_ENVIRONMENT/create_flow3.py`: mixed traffic route generation using the paper-style fleet composition.
- `SUMO_ENVIRONMENT/create_lane_reduction_flow.py`: Scenario 2 mainline-only route generation for temporary lane reduction.

## SUMO Configuration

- `configuration/new_config/`: Scenario 1 M25 on-ramp merging network and route files.
- `configuration/lane_reduction/`: Scenario 2 lane-reduction network, detectors, route placeholder, and netconvert source files.

## Experiment Modules

- `experiments/paper_experiments.py`: paper-derived experiment definitions.
- `experiments/run_paper_experiments.py`: dry-run and evaluation runner for paper-style cases.
- `experiments/agent_adapters.py`: checkpoint loading and deterministic action adapters for PPO, DDPG, and TD3.
- `evaluation/metrics.py`: experiment result aggregation and CSV writing.

## Comparison Algorithms

- `Ddpg/`: DDPG comparison algorithm retained from the original project.
- `TD3/`: TD3 comparison algorithm retained from the original project.
- `experiments/run_paper_experiments.py`: implements the current No VSL baseline by disabling MVSL control.

## Legacy Files

- `legacy/ppo/`: previous PPO variants and old feature-extractor prototypes.
- `legacy/sumo_environment/`: previous SUMO environments and old route generators.
- `legacy/scripts/`: one-off historical scripts retained for reference only.

Files under `legacy/` are not current reproduction entry points.

## Naming Policy

The current folder names are kept to avoid breaking existing imports and PyCharm configurations. New files use descriptive snake_case names:

- `control_utils.py`
- `create_lane_reduction_flow.py`
- `ppo_beta_transformer.py`
- `paper_experiments.py`
- `run_paper_experiments.py`
- `metrics.py`

Generated files should not be committed. Training and evaluation outputs belong under:

```text
outputs/
```

Ignored generated files include logs, CSV files, Excel files, model checkpoints, SUMO detector outputs, and PyCharm metadata.

## State Feedback Added For Moving Bottleneck Learning

The environment state now includes moving-bottleneck formation feedback so the DRL agent can learn whether its selected action produced an effective CAV control formation. The added features are:

- normalized speed limit
- normalized target longitudinal search gap
- normalized control-zone start
- normalized control-zone end
- control active flag
- CAV lane coverage ratio
- fallback-used flag
- selected-CAV count ratio

This links the action-selected moving-bottleneck geometry to the next observation and reward, allowing PPO to learn which gap and control zone choices are useful under each traffic state.
