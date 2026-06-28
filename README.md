# MVSL CAV Control With Transformer Beta-PPO

This project studies variable speed limit control for mixed highway traffic with Connected and Automated Vehicles (CAVs). The main controller is a Transformer-enhanced continuous PPO model using Beta action distributions. DDPG and TD3 are retained as comparison algorithms.

## Project Structure

```text
ShareCode/
  PPO/                     # Transformer Beta-PPO training and testing
  Ddpg/                    # DDPG comparison code
  TD3/                     # TD3 comparison code
  SUMO_ENVIRONMENT/        # SUMO environment, MVSL logic, CAV bottleneck control
  configuration/           # SUMO network, route, detector, and config files
  experiments/             # paper-style experiment definitions and runner
  evaluation/              # result aggregation helpers
  legacy/                  # historical scripts kept for reference only
  simulation_utilities/    # SUMO startup helpers
  get_configuration_path/  # Windows/PyCharm-safe config path resolution
  rl_utilities/            # reward functions
  outputs/                 # generated logs and trained models
```

The previous duplicated project folders were consolidated into the root-level folders above.

## Main Model

The PPO controller uses:

- a Transformer encoder for traffic state sequences;
- a Beta distribution policy for bounded continuous actions;
- a critic head sharing the encoded traffic features;
- PPO clipped policy updates with GAE.

Beta-PPO replaces the old Gaussian-noise-and-clamp action logic. Each raw action is sampled directly in `[0, 1]`, which is more appropriate for bounded VSL control variables.

The active implementation is:

```text
PPO/ppo_beta_transformer.py
```

`PPO/PPO_clipped.py` is kept only as a backward-compatible import wrapper.

The default training hyperparameters follow the paper-style setup:

- training episodes: `300`;
- update interval: `15` DRL steps;
- PPO epochs per update: `80`;
- actor learning rate: `0.0002`;
- critic learning rate: `0.001`;
- discount factor: `0.98`;
- GAE lambda: `0.95`;
- clip epsilon: `0.2`;
- entropy coefficient: `0.01`;
- hidden dimension: `256`.

## Action Design

The PPO action has four continuous dimensions:

```text
[speed_limit, longitudinal_search_gap, control_zone_start, control_zone_end]
```

These are mapped to physical controls in `SUMO_ENVIRONMENT/control_utils.py`:

- `speed_limit`: CAV speed limit, default range `60-110 km/h`;
- `longitudinal_search_gap`: speed-aware search gap using `v * headway + standstill_gap + vehicle_length`;
- `control_zone_start`: upstream control region start;
- `control_zone_end`: upstream control region end.

The longitudinal search gap is no longer a fixed distance. It changes with reference speed and a headway range, which is more realistic for highway traffic.

## Congestion-Triggered MVSL

The environment does not apply speed control at every DRL step. `CongestionDetector` first checks density, speed, queue length, and TIT/TET risk. MVSL is activated only when congestion or congestion risk persists. During free-flow traffic, no CAV speed control is applied.

## Moving Bottleneck Construction

`SUMO_ENVIRONMENT/moving_bottleneck.py` searches for CAVs inside the control zone by lane. It tries to form a cross-lane moving bottleneck with reasonable longitudinal spacing. If CAV coverage is insufficient, it falls back to controlling all available CAVs in the control zone instead of failing silently.

The moving-bottleneck construction result is fed back into the next state. This lets the DRL agent learn whether the selected longitudinal search gap and control zone produced an effective CAV formation. The added state feedback includes normalized speed limit, target gap, control-zone start/end, control activation, CAV coverage ratio, fallback flag, and selected-CAV count ratio.

The environment returns control diagnostics in `info`:

- `control_active`
- `coverage_ratio`
- `fallback_used`
- `selected_cav_count`
- `speed_limit_kmh`
- `target_gap_m`
- `control_start_m`
- `control_end_m`
- `formation_feedback`
- `reward_components`

## Reward Design

The reward is computed every SUMO simulation second and accumulated over one DRL aggregation step. It combines:

- bottleneck density closeness to the critical density;
- bottleneck average speed;
- safety exposure from TTC/TET/TIT;
- CAV formation quality when MVSL is active;
- a small speed-control cost to avoid unnecessary aggressive limits.

This keeps the learning objective aligned with the paper's evaluation logic: congestion relief, traffic efficiency, safety, and robust CAV moving-bottleneck construction.

## Windows And PyCharm Setup

1. Install SUMO for Windows.
2. Set the Windows environment variable `SUMO_HOME`, for example:

```text
C:\Program Files (x86)\Eclipse\Sumo
```

3. Open this project folder in PyCharm.
4. Create a Python virtual environment in PyCharm.
5. Install dependencies in the PyCharm terminal:

```bash
python -m pip install -r requirements.txt
```

6. If `traci` cannot be imported, add this path to the PyCharm run configuration `PYTHONPATH`:

```text
%SUMO_HOME%\tools
```

The project resolves SUMO config files from the project directory, so PyCharm working directory differences should not break the configuration path.

## Train PPO

In PyCharm, run `PPO/train_modify.py`.

Terminal equivalent:

```bash
python PPO/train_modify.py
```

Training writes logs and model checkpoints under:

```text
outputs/PPO_logs/
outputs/PPO_preTrained/
```

Each episode randomizes CAV penetration rate and traffic demand to improve policy robustness.

## Train DDPG And TD3 Baselines

DDPG and TD3 use the same MVSL action definition and SUMO environment as PPO. They use the latest traffic observation vector as the actor input, while PPO-Transformer uses the full state sequence.

Train DDPG:

```bash
python experiments/train_baseline_agents.py --method ddpg --scenario m25_on_ramp --episodes 300
```

Train TD3:

```bash
python experiments/train_baseline_agents.py --method td3 --scenario m25_on_ramp --episodes 300
```

Checkpoints are saved under:

```text
outputs/baselines/DDPG/
outputs/baselines/TD3/
```

## Test PPO

In PyCharm, run `PPO/test.py`.

Terminal equivalent:

```bash
python PPO/test.py
```

The test script loads checkpoints from:

```text
outputs/PPO_preTrained/
```

Testing uses deterministic Beta-policy mean actions and does not store evaluation samples in the PPO training buffer.

## Comparison Algorithms

DDPG and TD3 are kept for comparison:

```text
Ddpg/
TD3/
```

They are not deleted, but the recommended main research path is PPO with Transformer + Beta distribution.

The current No VSL baseline is implemented in `experiments/run_paper_experiments.py` by setting `disable_mvsl_control=True`.

## Experiment Modules

The experiment settings follow the paper:

- Scenario 1: M25 on-ramp merging bottleneck;
- Scenario 2: temporary lane-reduction bottleneck;
- baselines: No VSL, DDPG-MVSL, TD3-MVSL, PPO-Transformer-MVSL;
- CAV penetration sensitivity: 20%, 30%, 40%, 50%, 60%, 70%, 80%;
- longitudinal search-gap sensitivity: 5, 10, 15, 20, 25, 30 m;
- lane-number sensitivity: three-lane, four-lane, and five-lane settings.

The paper-style configs are in:

```text
experiments/paper_experiments.py
configuration/lane_reduction/
```

Run a dry preview in PyCharm or terminal:

```bash
python experiments/run_paper_experiments.py --experiment cav_penetration --dry-run
python experiments/run_paper_experiments.py --experiment longitudinal_gap --dry-run
python experiments/run_paper_experiments.py --experiment lane_count_gap --dry-run
python experiments/run_paper_experiments.py --experiment two_bottleneck_baselines --dry-run
```

Run actual evaluation with a trained PPO checkpoint:

```bash
python experiments/run_paper_experiments.py --experiment cav_penetration --checkpoint outputs/PPO_preTrained/SUMO_ENVIRONMENT_NEW_plus/PPO_SUMO_ENVIRONMENT_NEW_plus_0_1.pth
```

Run two-scenario model comparison with independent PPO, DDPG, and TD3 checkpoints:

```bash
python experiments/run_paper_experiments.py --experiment two_bottleneck_baselines ^
  --ppo-checkpoint outputs/PPO_preTrained/SUMO_ENVIRONMENT_NEW_plus/PPO_SUMO_ENVIRONMENT_NEW_plus_0_1.pth ^
  --ddpg-checkpoint outputs/baselines/DDPG/m25_on_ramp/seed_0_final ^
  --td3-checkpoint outputs/baselines/TD3/m25_on_ramp/seed_0_final
```

Use `^` for line continuation in Windows `cmd`. In PowerShell, use backticks instead.

Results are appended to:

```text
outputs/evaluation/paper_experiments.csv
```

Scenario 2 is now mapped to `configuration/lane_reduction/lane_reduction.sumocfg`. This network follows the paper layout: four-lane upstream control section, 296 m temporary lane-reduction bottleneck with one closed lane, and four-lane downstream recovery section. The route file is regenerated automatically before each lane-reduction run.

If you want to regenerate the lane-reduction network on Windows, run:

```bat
cd configuration\lane_reduction
"%SUMO_HOME%\bin\netconvert.exe" -c lane_reduction.netccfg
```

## Generated Files

Generated logs, checkpoints, CSV files, Excel files, temporary SUMO outputs, plots, and IDE metadata are ignored by `.gitignore`. Keep source code and SUMO configuration files in the repository; keep training products under `outputs/`.

Historical scripts and previous model/environment variants are kept under `legacy/` for reference. They are not current reproduction entry points.
