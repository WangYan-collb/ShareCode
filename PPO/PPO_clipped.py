import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, Categorical


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []

    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.state_values[:]
        del self.is_terminals[:]


class ActorCritic(nn.Module):
    """Transformer actor-critic with Beta policy for bounded continuous actions."""

    def __init__(
        self,
        state_dim,
        action_dim,
        has_continuous_action_space,
        action_std_init=0.6,
        sequence_length=30,
        hidden_dim=128,
        nhead=1,
        num_layers=2,
    ):
        super().__init__()
        self.has_continuous_action_space = has_continuous_action_space
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.sequence_length = sequence_length

        if has_continuous_action_space:
            self.input_projection = nn.Linear(state_dim, hidden_dim)
            self.position_embedding = nn.Parameter(torch.zeros(sequence_length, hidden_dim))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=nhead,
                dim_feedforward=hidden_dim * 4,
                dropout=0.1,
                batch_first=True,
            )
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.actor = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, action_dim * 2),
            )
            self.critic = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )
        else:
            self.actor = nn.Sequential(
                nn.Linear(state_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, action_dim),
                nn.Softmax(dim=-1),
            )
            self.critic = nn.Sequential(
                nn.Linear(state_dim, 128),
                nn.Tanh(),
                nn.Linear(128, 64),
                nn.Tanh(),
                nn.Linear(64, 1),
            )

    def _prepare_sequence(self, state):
        if state.dim() == 1:
            state = state.unsqueeze(0).repeat(self.sequence_length, 1)
        if state.dim() == 2:
            state = state.unsqueeze(0)
        if state.dim() != 3:
            raise ValueError(f"Expected state with 1, 2, or 3 dims, got shape {tuple(state.shape)}")

        seq_len = state.shape[1]
        if seq_len < self.sequence_length:
            pad = state[:, :1, :].repeat(1, self.sequence_length - seq_len, 1)
            state = torch.cat([pad, state], dim=1)
        elif seq_len > self.sequence_length:
            state = state[:, -self.sequence_length :, :]
        return state

    def _encode(self, state):
        state = self._prepare_sequence(state)
        x = self.input_projection(state)
        x = x + self.position_embedding.unsqueeze(0)
        encoded = self.transformer_encoder(x)
        return encoded.mean(dim=1)

    def _beta_dist_and_value(self, state):
        feature = self._encode(state)
        params = self.actor(feature)
        alpha_logits, beta_logits = params.chunk(2, dim=-1)
        alpha = F.softplus(alpha_logits) + 1.0
        beta = F.softplus(beta_logits) + 1.0
        return Beta(alpha, beta), self.critic(feature)

    def set_action_std(self, new_action_std):
        # Kept for compatibility with old training scripts. Beta-PPO does not use Gaussian std.
        return None

    def forward(self):
        raise NotImplementedError

    def act(self, state, deterministic=False):
        if self.has_continuous_action_space:
            dist, state_val = self._beta_dist_and_value(state)
            action = dist.mean if deterministic else dist.sample()
            action_logprob = dist.log_prob(action).sum(dim=-1)
            return action.detach(), action_logprob.detach(), state_val.detach()

        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        action = dist.sample()
        action_logprob = dist.log_prob(action)
        state_val = self.critic(state)
        return action.item(), action_logprob.detach(), state_val.detach()

    def evaluate(self, state, action):
        if self.has_continuous_action_space:
            dist, state_values = self._beta_dist_and_value(state)
            if action.dim() == 1:
                action = action.unsqueeze(0)
            action = torch.clamp(action, 1e-6, 1.0 - 1e-6)
            action_logprobs = dist.log_prob(action).sum(dim=-1)
            dist_entropy = dist.entropy().sum(dim=-1)
            return action_logprobs, state_values, dist_entropy

        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(state)
        return action_logprobs, state_values, dist_entropy


class PPO:
    def __init__(
        self,
        state_dim,
        action_dim,
        lr_actor,
        lr_critic,
        gamma,
        K_epochs,
        eps_clip,
        has_continuous_action_space,
        action_std_init=0.6,
    ):
        self.has_continuous_action_space = has_continuous_action_space
        self.action_std = action_std_init
        self.last_action = None
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.buffer = RolloutBuffer()

        self.policy = ActorCritic(state_dim, action_dim, has_continuous_action_space, action_std_init).to(device)
        self.policy_old = ActorCritic(state_dim, action_dim, has_continuous_action_space, action_std_init).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr_actor)
        self.MseLoss = nn.MSELoss()

    def set_action_std(self, new_action_std):
        self.action_std = new_action_std

    def decay_action_std(self, action_std_decay_rate, min_action_std):
        # Compatibility no-op. Exploration is learned through Beta distribution parameters.
        self.action_std = max(min_action_std, self.action_std - action_std_decay_rate)

    def store_transition(self, state, action, reward, state_value, done):
        self.buffer.states.append(torch.as_tensor(state, dtype=torch.float32).to(device))
        self.buffer.actions.append(torch.as_tensor(action, dtype=torch.float32).to(device))
        self.buffer.rewards.append(reward)
        self.buffer.state_values.append(torch.as_tensor(state_value, dtype=torch.float32).to(device))
        self.buffer.is_terminals.append(done)

    def select_action(self, state):
        with torch.no_grad():
            state = torch.as_tensor(state, dtype=torch.float32).to(device)
            action, action_logprob, state_val = self.policy_old.act(state)

        if self.has_continuous_action_space:
            self.buffer.states.append(self.policy_old._prepare_sequence(state).squeeze(0).detach())
            self.buffer.actions.append(action.squeeze(0).detach())
            self.buffer.logprobs.append(action_logprob.squeeze().detach())
            self.buffer.state_values.append(state_val.squeeze().detach())
            self.last_action = action
            return action.detach().cpu().numpy().flatten()

        self.buffer.states.append(state)
        self.buffer.actions.append(torch.as_tensor(action).to(device))
        self.buffer.logprobs.append(action_logprob)
        self.buffer.state_values.append(state_val)
        return action.item()

    def get_last_action(self):
        return self.last_action

    def update(self):
        if not self.buffer.rewards:
            return

        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.buffer.rewards), reversed(self.buffer.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        if len(rewards) > 1:
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        old_states = torch.stack(self.buffer.states, dim=0).detach().to(device)
        old_actions = torch.stack(self.buffer.actions, dim=0).detach().to(device)
        old_logprobs = torch.stack(self.buffer.logprobs, dim=0).detach().to(device)
        old_state_values = torch.stack(self.buffer.state_values, dim=0).detach().to(device)

        advantages = rewards.detach() - old_state_values.detach().reshape(-1)

        for _ in range(self.K_epochs):
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            state_values = torch.squeeze(state_values)
            ratios = torch.exp(logprobs - old_logprobs.detach())
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, rewards) - 0.01 * dist_entropy

            self.optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
            self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())
        self.buffer.clear()

    def save(self, checkpoint_path):
        torch.save(self.policy_old.state_dict(), checkpoint_path)

    def load(self, checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=lambda storage, loc: storage)
        self.policy_old.load_state_dict(state_dict)
        self.policy.load_state_dict(state_dict)
