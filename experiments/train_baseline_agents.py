import argparse
from pathlib import Path
import random
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from argss import args as off_policy_args
from experiments.agent_adapters import state_to_vector
from SUMO_ENVIRONMENT.sumo_env_two_actions import SumoEnv


def build_agent(method, state_dim, action_dim, output_dir, epsilon):
    if method == "ddpg":
        from Ddpg.DDPG import DDPG

        return DDPG(
            state_dim,
            action_dim,
            max_action=1.0,
            memory_size=off_policy_args.capacity,
            prioritized=False,
            run_dir=output_dir / "logs",
            Is_training=True,
            epsilon=epsilon,
        )
    if method == "td3":
        from TD3.TD_3 import TD3

        return TD3(
            state_dim,
            action_dim,
            max_action=1.0,
            capacity=off_policy_args.capacity,
            prioritized=False,
            run_dir=output_dir / "logs",
            Is_training=True,
            epsilon=epsilon,
        )
    raise ValueError(f"Unsupported baseline method: {method}")


def replay_size(agent, method):
    if method == "ddpg":
        return len(agent.replay_buffer.storage)
    return len(agent.memory.storage)


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = SumoEnv()
    env.seed(args.seed)
    env.scenario_name = args.scenario
    env.randomize_training_demand = True

    state_dim = len(env.observation_space.sample())
    action_dim = len(env.action_space.sample())
    output_dir = Path(args.output_dir) / args.method.upper() / args.scenario
    output_dir.mkdir(parents=True, exist_ok=True)

    max_steps = int(env.simulation_time / env.aggregation_time)
    epsilon = max(args.episodes * max_steps, 1)
    agent = build_agent(args.method, state_dim, action_dim, output_dir, epsilon)

    total_steps = 0
    for episode in range(args.episodes):
        state_sequence = env.reset()
        state = state_to_vector(state_sequence)
        episode_reward = 0.0

        for _ in range(max_steps):
            action = agent.select_action(state)
            next_state_sequence, reward, done, _info = env.step(action, args.method.upper(), False)
            next_state = state_to_vector(next_state_sequence)

            agent.store_transition(
                state,
                next_state,
                np.asarray(action, dtype=np.float32),
                np.asarray([reward], dtype=np.float32),
                np.asarray([done], dtype=np.float32),
            )

            if replay_size(agent, args.method) >= off_policy_args.batch_size:
                if args.method == "ddpg":
                    agent.update()
                else:
                    agent.update(off_policy_args.update_iteration)

            state = next_state
            episode_reward += float(reward)
            total_steps += 1
            if done:
                break

        env.close()
        if (episode + 1) % args.save_interval == 0:
            checkpoint_dir = output_dir / f"seed_{args.seed}_episode_{episode + 1}"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            agent.save(checkpoint_dir)
        print(f"{args.method.upper()} episode {episode + 1}/{args.episodes}, reward={episode_reward:.3f}")

    final_dir = output_dir / f"seed_{args.seed}_final"
    final_dir.mkdir(parents=True, exist_ok=True)
    agent.save(final_dir)
    print(f"Saved final checkpoint to {final_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train DDPG or TD3 baselines on the MVSL SUMO environment.")
    parser.add_argument("--method", choices=["ddpg", "td3"], required=True)
    parser.add_argument("--scenario", choices=["m25_on_ramp", "lane_reduction"], default="m25_on_ramp")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--output-dir", default="outputs/baselines")
    parsed_args = parser.parse_args()
    train(parsed_args)


if __name__ == "__main__":
    main()
