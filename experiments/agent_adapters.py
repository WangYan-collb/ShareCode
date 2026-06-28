from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def state_to_vector(state):
    state_array = np.asarray(state, dtype=np.float32)
    if state_array.ndim == 1:
        return state_array
    return state_array[-1].astype(np.float32)


class PPOAgentAdapter:
    def __init__(self, env, checkpoint):
        from ppo_beta_transformer import PPO

        if checkpoint is None:
            raise ValueError("PPO evaluation requires --ppo-checkpoint or --checkpoint.")

        state_dim = len(env.observation_space.sample())
        action_dim = len(env.action_space.sample())
        self.agent = PPO(
            state_dim,
            action_dim,
            lr_actor=0.0002,
            lr_critic=0.001,
            gamma=0.98,
            K_epochs=80,
            eps_clip=0.2,
            has_continuous_action_space=True,
            action_std_init=1e-7,
        )
        self.agent.load(checkpoint)

    def select_action(self, state):
        return self.agent.select_action(state, deterministic=True, store=False)


class DDPGAgentAdapter:
    def __init__(self, env, checkpoint):
        from Ddpg.model import Actor

        if checkpoint is None:
            raise ValueError("DDPG evaluation requires --ddpg-checkpoint.")

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        state_dim = len(env.observation_space.sample())
        action_dim = len(env.action_space.sample())
        self.actor = Actor(state_dim, action_dim, max_action=1.0).to(self.device)
        actor_path = Path(checkpoint) / "actor.pth"
        self.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
        self.actor.eval()

    def select_action(self, state):
        state_tensor = torch.as_tensor(state_to_vector(state), dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy().flatten()
        return np.clip(action, 0.0, 1.0).astype(np.float32)


class TD3Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action=1.0):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 400)
        self.fc2 = nn.Linear(400, 300)
        self.fc3 = nn.Linear(300, action_dim)
        self.max_action = max_action

    def forward(self, state):
        action = F.relu(self.fc1(state))
        action = F.relu(self.fc2(action))
        action = torch.sigmoid(self.fc3(action)) * self.max_action
        return action


class TD3AgentAdapter:
    def __init__(self, env, checkpoint):
        if checkpoint is None:
            raise ValueError("TD3 evaluation requires --td3-checkpoint.")

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        state_dim = len(env.observation_space.sample())
        action_dim = len(env.action_space.sample())
        self.actor = TD3Actor(state_dim, action_dim, max_action=1.0).to(self.device)
        actor_path = Path(checkpoint) / "actor.pth"
        self.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
        self.actor.eval()

    def select_action(self, state):
        state_tensor = torch.as_tensor(state_to_vector(state), dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy().flatten()
        return np.clip(action, 0.0, 1.0).astype(np.float32)


def build_eval_agent(env, control_method, checkpoint_paths):
    if control_method == "ppo_transformer_mvsl":
        return PPOAgentAdapter(env, checkpoint_paths.get("ppo"))
    if control_method == "ddpg_mvsl":
        return DDPGAgentAdapter(env, checkpoint_paths.get("ddpg"))
    if control_method == "td3_mvsl":
        return TD3AgentAdapter(env, checkpoint_paths.get("td3"))
    raise ValueError(f"Unsupported controlled method: {control_method}")
