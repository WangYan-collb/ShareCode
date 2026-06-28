import numpy as np
import torch
from torch import nn

def fanin_init(size, fanin=None):
    fanin = fanin or size[0]
    v = 1. / np.sqrt(fanin)
    return torch.Tensor(size).uniform_(-v, v)


class Actor(nn.Module):
    def __init__(self, nb_states, nb_actions,max_action ,hidden1=400, hidden2=300, init_w=3e-3):
        super(Actor, self).__init__()
        self.max_action = max_action
        self.fc1 = nn.Linear(nb_states, hidden1)
        self.ln1 =nn.LayerNorm(hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.ln2 =nn.LayerNorm(hidden2)
        self.fc3 = nn.Linear(hidden2, nb_actions)

        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        self.init_weights(init_w)
        # self.to(device)

    def init_weights(self, init_w):
        self.fc1.weight.data = fanin_init(self.fc1.weight.data.size())
        self.fc2.weight.data = fanin_init(self.fc2.weight.data.size())
        self.fc3.weight.data.uniform_(-init_w, init_w)

    def forward(self, x):
        # print(x.size())
        out = self.fc1(x)
        # print(out.size())
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        out = self.tanh(out)
        action = torch.tanh(out.clone())
        # action = torch.sigmoid(out.clone())

        # # Scale the action to be within the desired range
        # action = action * self.max_action
        #乘max_action
        # out*=self.max_ation
        return action


class Critic(nn.Module):
    def __init__(self, nb_states, nb_actions, hidden1=400, hidden2=300, init_w=3e-3):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(nb_states, hidden1)
        self.ln1 =nn.LayerNorm(hidden1)
        self.fc2 = nn.Linear(hidden1 + nb_actions, hidden2)
        self.ln2 =nn.LayerNorm(hidden2)
        self.fc3 = nn.Linear(hidden2, 1)
        self.relu = nn.ReLU()
        self.init_weights(init_w)

    def init_weights(self, init_w):
        self.fc1.weight.data = fanin_init(self.fc1.weight.data.size())
        self.fc2.weight.data = fanin_init(self.fc2.weight.data.size())
        self.fc3.weight.data.uniform_(-init_w, init_w)

    def forward(self, xs):
        x, a = xs
        out = self.fc1(x)
        out = self.relu(out)
        # debug()
        out = self.fc2(torch.cat([out, a], 1))
        out = self.relu(out)
        out = self.fc3(out)
        return out