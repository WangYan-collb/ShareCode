import argparse
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "PPO") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "PPO"))

from evaluation.metrics import append_summary_csv, summarize_case
from experiments.paper_experiments import (
    cav_penetration_cases,
    lane_count_gap_cases,
    longitudinal_gap_cases,
    two_bottleneck_baseline_cases,
)


def build_cases(experiment, seeds):
    if experiment == "cav_penetration":
        return cav_penetration_cases(seeds)
    if experiment == "longitudinal_gap":
        return longitudinal_gap_cases(seeds)
    if experiment == "lane_count_gap":
        return lane_count_gap_cases(seeds)
    if experiment == "two_bottleneck_baselines":
        return two_bottleneck_baseline_cases(seeds)
    raise ValueError(f"Unknown experiment: {experiment}")


def configure_env(env, scenario):
    env.randomize_training_demand = False
    env.test_cav_penetration = scenario.cav_penetration
    env.test_main_flow = scenario.main_flow
    env.test_ramp_flow = scenario.ramp_flow
    env.fixed_target_gap_m = scenario.fixed_gap_m
    env.scenario_name = scenario.name
    env.lane_count = scenario.lane_count


def run_case(case, checkpoint_paths, max_steps=None):
    import numpy as np
    import torch
    from SUMO_ENVIRONMENT.sumo_env_two_actions import SumoEnv
    from experiments.agent_adapters import build_eval_agent

    random.seed(case.seed)
    np.random.seed(case.seed)
    torch.manual_seed(case.seed)

    env = SumoEnv()
    configure_env(env, case.scenario)
    agent = None
    if case.control_method != "no_vsl":
        agent = build_eval_agent(env, case.control_method, checkpoint_paths)
    max_ep_len = int(env.sim_length) if max_steps is None else max_steps

    rewards = []
    infos = []
    try:
        state = env.reset()
        for _ in range(max_ep_len):
            if case.control_method == "no_vsl":
                action = np.array([1.0, 0.5, 0.0, 1.0], dtype=np.float32)
                env.disable_mvsl_control = True
            else:
                env.disable_mvsl_control = False
                action = agent.select_action(state)
            state, reward, done, info = env.step(action, case.control_method, True)
            rewards.append(float(reward))
            infos.append(info)
            if done:
                break
    finally:
        env.close()

    return summarize_case(case, rewards, infos)


def main():
    parser = argparse.ArgumentParser(description="Run paper-style MVSL experiments.")
    parser.add_argument(
        "--experiment",
        choices=["cav_penetration", "longitudinal_gap", "lane_count_gap", "two_bottleneck_baselines"],
        required=True,
    )
    parser.add_argument("--checkpoint", default="", help="Backward-compatible alias for --ppo-checkpoint.")
    parser.add_argument("--ppo-checkpoint", default="")
    parser.add_argument("--ddpg-checkpoint", default="")
    parser.add_argument("--td3-checkpoint", default="")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output", default="outputs/evaluation/paper_experiments.csv")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    cases = build_cases(args.experiment, seeds)

    if args.dry_run:
        for case in cases:
            print(case)
        print(f"Total cases: {len(cases)}")
        return

    ppo_checkpoint = args.ppo_checkpoint or args.checkpoint
    checkpoint_paths = {
        "ppo": Path(ppo_checkpoint) if ppo_checkpoint else None,
        "ddpg": Path(args.ddpg_checkpoint) if args.ddpg_checkpoint else None,
        "td3": Path(args.td3_checkpoint) if args.td3_checkpoint else None,
    }
    for case in cases:
        print(f"Running {case.name}")
        summary = run_case(case, checkpoint_paths, args.max_steps)
        append_summary_csv(args.output, summary)
        print(summary)


if __name__ == "__main__":
    main()
