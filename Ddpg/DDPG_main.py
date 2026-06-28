from experiments.train_baseline_agents import train


class Args:
    method = "ddpg"
    scenario = "m25_on_ramp"
    episodes = 300
    seed = 0
    save_interval = 50
    output_dir = "outputs/baselines"


if __name__ == "__main__":
    train(Args())
