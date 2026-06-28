import torch
import torch.nn as nn
from torch.distributions import MultivariateNormal, Categorical
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


################################## RolloutBuffer ##################################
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



################################## ActorCritic Network with Transformer ##################################
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, has_continuous_action_space=True, action_std_init=0.1, nhead=None,
                 num_encoder_layers=2):
        super(ActorCritic, self).__init__()

        self.has_continuous_action_space = has_continuous_action_space
        self.action_std = action_std_init
        self.action_dim = action_dim

        # Transformer parameters
        self.state_dim = state_dim
        self.transformer_hidden_size = 256
        self.nhead = nhead
        self.num_encoder_layers = num_encoder_layers
        if nhead is None:
            # Automatically determine a valid number of heads
            for i in range(1, state_dim + 1):
                if state_dim % i == 0:
                    nhead = i
            print(f"nhead is set to {nhead}")

        assert state_dim % nhead == 0, "state_dim must be divisible by nhead"

        # Positional encoding for time steps (optional, useful for time-dependent data)
        self.positional_encoding = nn.Parameter(torch.zeros(30, self.state_dim))  # Assuming 30 time steps

        # Transformer Encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=state_dim,

            nhead=nhead,
            dim_feedforward=512,
            batch_first=True  # Set this to True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_encoder_layers)

        # Feature projection (optional): From state_dim to hidden size of Transformer if needed
        self.fc_in = nn.Linear(state_dim, self.transformer_hidden_size)

        # Actor network
        if has_continuous_action_space:
            self.actor = nn.Sequential(
                self.fc_in,
                nn.Linear(self.transformer_hidden_size, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, action_dim),
                nn.Sigmoid()  # Assumes action output in [0, 1] range
            )
            self.action_var = torch.full((action_dim,), self.action_std ** 2).to(device)
        else:
            self.actor = nn.Sequential(
                self.fc_in,
                nn.Linear(self.transformer_hidden_size, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, action_dim),
                nn.Softmax(dim=-1)
            )

        # Critic network
        self.critic = nn.Sequential(
            self.fc_in,
            nn.Linear(self.transformer_hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, state_seq):
        # Add positional encoding (optional)
        state_seq = state_seq + self.positional_encoding
        print(f"Input state_seq shape: {state_seq.shape}")
        # Pass through transformer encoder
        transformer_out = self.transformer_encoder(state_seq)  # (batch_size, seq_len, d_model)
        print(f"Transformer output shape: {transformer_out.shape}")
        # Pooling: Take the mean of all time steps
        pooled_output = torch.mean(transformer_out, dim=1)  # (batch_size, d_model)
        print(f"Pooled output shape: {pooled_output.shape}")
        # Pass the pooled output to the Actor and Critic networks
        if self.has_continuous_action_space:
            action_probs = self.actor(pooled_output)
            print(f"Action probabilities shape: {action_probs.shape}")
            state_val = self.critic(pooled_output)
            print(f"State value shape: {state_val.shape}")
            return action_probs, state_val
        else:
            action_probs = self.actor(pooled_output)
            dist = Categorical(action_probs)
            action = dist.sample()
            state_val = self.critic(pooled_output)
            return action, state_val

    def evaluate(self, state_seq, action):
        # Add positional encoding (optional)
        state_seq = state_seq + self.positional_encoding

        # Transformer forward pass
        transformer_out = self.transformer_encoder(state_seq)

        # Pooling: Take the mean of all time steps
        pooled_output = torch.mean(transformer_out, dim=1)

        if self.has_continuous_action_space:
            action_mean = self.actor(pooled_output)
            action_mean = torch.clamp(action_mean, 0, 1)
            action_var = self.action_var.expand_as(action_mean)
            cov_mat = torch.diag_embed(action_var).to(device)
            dist = MultivariateNormal(action_mean, cov_mat)
        else:
            action_probs = self.actor(pooled_output)
            dist = Categorical(action_probs)

        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(pooled_output)

        return action_logprobs, state_values, dist_entropy


################################## PPO Agent ##################################
class PPO:
    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip,
                 has_continuous_action_space=True, action_std_init=0.1, nhead=None, num_encoder_layers=2):
        self.has_continuous_action_space = has_continuous_action_space
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.last_action = None
        self.buffer = RolloutBuffer()

        self.policy = ActorCritic(state_dim, action_dim, has_continuous_action_space, action_std_init, nhead,
                                  num_encoder_layers).to(device)
        self.policy_old = ActorCritic(state_dim, action_dim, has_continuous_action_space, action_std_init, nhead,
                                      num_encoder_layers).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        # Simplified optimizer creation
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr_actor)

        self.MseLoss = nn.MSELoss()

    def select_action(self, state_seq):
        """Selects the action for the next control cycle (30s) based on the current sequence of states"""
        with torch.no_grad():
            state_seq = torch.FloatTensor(state_seq).unsqueeze(0).to(device)  # (1, 30, state_dim)
            action_mean, _ = self.policy_old(state_seq)

            if self.has_continuous_action_space:
                action = action_mean + torch.randn_like(action_mean) * self.policy.action_std
                action = torch.clamp(action, 0, 1)
            else:
                dist = Categorical(action_mean)
                action = dist.sample()
            self.last_action = action
            return action.detach().cpu().numpy().flatten() if self.has_continuous_action_space else action.item()
    def get_last_action(self):
        return self.last_action

    def store_transition(self, state, action, reward, state_value, done):
        """Stores a single transition of state, action, reward, state_value, logprob, and terminal flag"""
        self.buffer.states.append(state)
        self.buffer.actions.append(action)
        self.buffer.rewards.append(reward)
        self.buffer.state_values.append(state_value)

        self.buffer.is_terminals.append(done)
    def update(self):
        """Updates the policy using the stored data in the Buffer_one"""
        rewards = []
        discounted_reward = 0
        for reward_seq in reversed(self.buffer.rewards):
            for reward in reversed(reward_seq):
                discounted_reward = reward + (self.gamma * discounted_reward)
                rewards.insert(0, discounted_reward)

        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        old_states = torch.stack(self.buffer.states).detach().to(device)
        old_actions = torch.stack(self.buffer.actions).detach().to(device)

        old_logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)

        advantages = rewards - state_values.detach()

        for _ in range(self.K_epochs):
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)

            ratios = torch.exp(logprobs - old_logprobs.detach())
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, rewards) - 0.01 * dist_entropy

            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())
        self.buffer.clear()

    def save(self, checkpoint_path):
        torch.save(self.policy_old.state_dict(), checkpoint_path)

    def load(self, checkpoint_path):
        self.policy_old.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))
        self.policy.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))

