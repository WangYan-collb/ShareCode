"""Experiment settings derived from the paper.

The paper evaluates:
- Scenario 1: M25 on-ramp merging bottleneck.
- Scenario 2: lane-reduction bottleneck.
- Baselines: No VSL, DDPG-MVSL, TD3-MVSL, PPO-Transformer-MVSL.
- Reference CAV penetration: 30%.
- CAV sensitivity: 20% to 80%.
- Longitudinal search gap sensitivity: 5, 10, 15, 20, 25, 30 m.
- Lane-number sensitivity: three-lane and four-lane settings.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    description: str
    main_flow: list[int]
    ramp_flow: list[int]
    lane_count: int
    cav_penetration: float = 0.3
    fixed_gap_m: float | None = None
    sumo_config: str = ""


@dataclass(frozen=True)
class ExperimentCase:
    name: str
    scenario: ScenarioConfig
    control_method: str
    seed: int


# Scenario 1 follows the M25 on-ramp merging setup used by the existing SUMO
# network: four-lane upstream mainline, one-lane on-ramp, five-lane merge area.
M25_ON_RAMP = ScenarioConfig(
    name="m25_on_ramp",
    description="Scenario 1: M25 on-ramp merging bottleneck",
    main_flow=[4293, 4293, 4293, 4293, 4293, 4293],
    ramp_flow=[2446, 2446, 2446, 2446, 2446, 2446],
    lane_count=5,
    cav_penetration=0.3,
    sumo_config="configuration/new_config/lanemerge.sumocfg",
)


# Scenario 2 follows the paper lane-reduction setup: four lanes upstream,
# one lane closed through the 296 m bottleneck, and four lanes downstream.
LANE_REDUCTION = ScenarioConfig(
    name="lane_reduction",
    description="Scenario 2: temporary lane-reduction bottleneck",
    main_flow=[4293, 4293, 4293, 4293, 4293, 4293],
    ramp_flow=[0, 0, 0, 0, 0, 0],
    lane_count=4,
    cav_penetration=0.3,
    sumo_config="configuration/lane_reduction/lane_reduction.sumocfg",
)


CONTROL_METHODS = [
    "no_vsl",
    "ddpg_mvsl",
    "td3_mvsl",
    "ppo_transformer_mvsl",
]

CAV_PENETRATION_RATES = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
LONGITUDINAL_GAP_CANDIDATES_M = [5, 10, 15, 20, 25, 30]
LANE_COUNT_CANDIDATES = [3, 4, 5]
DEFAULT_SEEDS = [0, 1, 2, 3, 4]


def cav_penetration_cases(seeds=None):
    seeds = DEFAULT_SEEDS if seeds is None else seeds
    cases = []
    for rate in CAV_PENETRATION_RATES:
        for seed in seeds:
            scenario = ScenarioConfig(
                **{**M25_ON_RAMP.__dict__, "cav_penetration": rate}
            )
            cases.append(ExperimentCase(f"cav_{int(rate * 100)}_seed_{seed}", scenario, "ppo_transformer_mvsl", seed))
    return cases


def longitudinal_gap_cases(seeds=None):
    seeds = DEFAULT_SEEDS if seeds is None else seeds
    cases = []
    for gap in LONGITUDINAL_GAP_CANDIDATES_M:
        for seed in seeds:
            scenario = ScenarioConfig(
                **{**M25_ON_RAMP.__dict__, "cav_penetration": 0.3, "fixed_gap_m": gap}
            )
            cases.append(ExperimentCase(f"gap_{gap}_seed_{seed}", scenario, "ppo_transformer_mvsl", seed))
    return cases


def lane_count_gap_cases(seeds=None):
    seeds = DEFAULT_SEEDS if seeds is None else seeds
    cases = []
    for lane_count in LANE_COUNT_CANDIDATES:
        for rate in CAV_PENETRATION_RATES:
            for gap in LONGITUDINAL_GAP_CANDIDATES_M:
                for seed in seeds:
                    scenario = ScenarioConfig(
                        **{
                            **M25_ON_RAMP.__dict__,
                            "lane_count": lane_count,
                            "cav_penetration": rate,
                            "fixed_gap_m": gap,
                        }
                    )
                    cases.append(
                        ExperimentCase(
                            f"lane_{lane_count}_cav_{int(rate * 100)}_gap_{gap}_seed_{seed}",
                            scenario,
                            "ppo_transformer_mvsl",
                            seed,
                        )
                    )
    return cases


def two_bottleneck_baseline_cases(seeds=None):
    seeds = DEFAULT_SEEDS if seeds is None else seeds
    scenarios = [M25_ON_RAMP, LANE_REDUCTION]
    cases = []
    for scenario in scenarios:
        for method in CONTROL_METHODS:
            for seed in seeds:
                cases.append(ExperimentCase(f"{scenario.name}_{method}_seed_{seed}", scenario, method, seed))
    return cases
