from argss import *
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensorboardX import SummaryWriter

from Ddpg.random_process import OrnsteinUhlenbeckProcess
from Buffer_one.tree import Memory

from Ddpg.buffer import Replay_buffer
from util import to_numpy, to_tensor

device = 'cuda' if torch.cuda.is_available() else 'cpu'
def soft_update(target, source, tau):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(
            target_param.data * (1.0 - tau) + param.data * tau
        )

class Actor(nn.Module):

    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()

        self.fc1 = nn.Linear(state_dim, 400)
        self.fc2 = nn.Linear(400, 300)
        self.fc3 = nn.Linear(300, action_dim)

        self.max_action = max_action

    def forward(self, state):
        a = F.relu(self.fc1(state))
        a = F.relu(self.fc2(a))
        # a = torch.tanh(self.fc3(a)) * self.max_action
        a = torch.sigmoid(self.fc3(a)) * self.max_action
        return a



class Critic(nn.Module):

    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()

        self.fc1 = nn.Linear(state_dim + action_dim, 400)
        self.fc2 = nn.Linear(400, 300)
        self.fc3 = nn.Linear(300, 1)

    def forward(self, state, action):
        state_action = torch.cat([state, action], 1)

        q = F.relu(self.fc1(state_action))
        q = F.relu(self.fc2(q))
        q = self.fc3(q)
        return q


class TD3():
    def __init__(self, state_dim, action_dim, max_action, capacity,prioritized,run_dir,Is_training,epsilon):
        self.last_action=None
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.capacity =  capacity
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(device)
        self.critic_1 = Critic(state_dim, action_dim).to(device)
        self.critic_1_target = Critic(state_dim, action_dim).to(device)
        self.critic_2 = Critic(state_dim, action_dim).to(device)
        self.critic_2_target = Critic(state_dim, action_dim).to(device)

        self.actor_optimizer = optim.Adam(self.actor.parameters())
        self.critic_1_optimizer = optim.Adam(self.critic_1.parameters())
        self.critic_2_optimizer = optim.Adam(self.critic_2.parameters())

        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_1_target.load_state_dict(self.critic_1.state_dict())
        self.critic_2_target.load_state_dict(self.critic_2.state_dict())

        self.max_action = max_action
        self.prioritized = prioritized
        if self.prioritized:
            self.memory = Memory(self.capacity)
        else:
            self.memory = Replay_buffer(self.capacity)

        self.run_dir = run_dir
        self.writer = SummaryWriter(str(self.run_dir))


        self.num_critic_update_iteration = 0
        self.num_actor_update_iteration = 0
        self.num_training = 0

        self.is_training = Is_training
        self.sigma = args.sigma  # 高斯噪声的标准差，均值设为0
        # Hyper-parameters
        self.batch_size = args.batch_size
        self.tau = args.tau
        self.discount = args.gamma

        self.random_process = OrnsteinUhlenbeckProcess(size=action_dim, theta=args.ou_theta, mu=args.ou_mu,
                                                       sigma=args.ou_sigma)
        self.depsilon = 1.0 / epsilon

        self.epsilon = 1.0

    def store_transition(self, s, s_, a, r, done):
        # print(type(s), s.shape if hasattr(s, 'shape') else None)
        # s  [1.000e+00 8.000e-02 6.774e+02 3.440e+01]
        # s_  [-0.15384634]
        # r  0.0

        # print(type(s_), s_.shape if hasattr(s_, 'shape') else None)
        # print(type(a))
        # print(a)
        # print(type(r))
        # print(type(done))
        # a = np.array(a)
        if self.prioritized:  # prioritized replay
            # transition = np.hstack((s, s_, [a, r]))
            # s=np.array(s)
            # s_=np.array(s_)

            # a_float64 = a[0].astype(np.float64)
            # a_float64_array = np.array([a_float64], dtype=np.float64)
            s = s.reshape(1, -1)
            s_ = s_.reshape(1, -1)
            a = a.reshape(1, -1)
            # a_float64_array = a_float64_array.reshape(1, -1)
            r=np.array(r)
            r = r.reshape(1, -1)
            done = done.reshape(1, -1)
            transition = np.concatenate((s, s_, a, r, done), axis=1)
            print(transition)
            # transition = np.vstack((s, s_, a_float64_array, r, done))
            # transition = np.vstack(
            #     (s.reshape(1, -1), s_.reshape(1, -1), a.reshape(1, -1), np.array([[r]]), np.array([[done]])))
            # transition = np.vstack((s, s_, a_float64, r, done))
            self.memory.store(transition)  # have high priority for newly arrived transition
        else:  # random replay
            self.memory.push((s, s_, a, r, done))

    def select_action(self, state, decay_epsilon=True):

        state = torch.tensor(state.reshape(1, -1)).float().to(device)
        action = self.actor(state).cpu().data.numpy().flatten()

        action += self.is_training * max(self.epsilon, 0.00001) * np.random.normal(0, 0.5, size=self.action_dim)
        if decay_epsilon:
            self.epsilon -= self.depsilon
        action = action.clip(-self.max_action, self.max_action)
        self.last_action = action  # 记录当前步的动作
        return action
    def get_last_action(self):
        return self.last_action
    def update(self, num_iteration):

        if self.num_training % 500 == 0:
            print("====================================")
            print("model has been trained for {} times...".format(self.num_training))
            print("====================================")
        for i in range(num_iteration):
            if self.prioritized:
                tree_idx, batch_memory, ISWeights = self.memory.sample(self.batch_size)
                ISWeights=np.sqrt(ISWeights)
                ISWeights = torch.tensor(ISWeights, dtype=torch.float32).to(device)
                print("树的标记", tree_idx)
                # print(batch_memory)
                # print(len(batch_memory))
                x, y, u, r, d = [], [], [], [], []
                for transition in batch_memory:
                    # 后期如果修改动作或者状态是，这里可以获取动作和状态。
                    x.append(np.array(transition[0:self.state_dim]))
                    y.append(np.array(transition[self.state_dim:self.state_dim * 2]))
                    u.append(np.array(transition[self.state_dim * 2:self.state_dim * 2 + self.action_dim]))
                    r.append(np.array(transition[self.state_dim * 2 + self.action_dim]))
                    d.append(np.array(transition[-1]))
                x = np.array(x)
                y = np.array(y)

                u = np.array(u)
                # u = u.reshape(-1, 1)

                r = np.array(r)
                # r = r.reshape(-1, 1)

                d = np.array(d)
                # d = d.reshape(-1, 1)
                # print(x)
                # print(d)
                # x, y, u, r, d = zip(*batch_memory)

                # state = to_tensor(x).to(device)
                # action = to_tensor(u).to(device)
                # next_state = to_tensor(y).to(device)
                # done = to_tensor(1 - d).to(device)
                # reward = to_tensor(r).to(device)
                # print(state)
                # print(state.size())
                # print(next_state.size())

            else:
                x, y, u, r, d = self.memory.sample(self.batch_size)

            state = to_tensor(x).to(device)
            action = to_tensor(u).to(device)
            next_state = to_tensor(y).to(device)
            done = to_tensor(1 - d).to(device)
            reward = to_tensor(r).to(device)
            # x, y, u, r, d = self.memory.sample(args.batch_size)
            # state = torch.FloatTensor(x).to(device)
            # action = torch.FloatTensor(u).to(device)
            # next_state = torch.FloatTensor(y).to(device)
            # done = torch.FloatTensor(d).to(device)
            # reward = torch.FloatTensor(r).to(device)
            print(state.size())
            print(action.size())
            print(self.actor_target(next_state).size())
            # Select next action according to target policy:
            noise = torch.ones_like(action).data.normal_(0, args.policy_noise).to(device)
            noise = noise.clamp(-args.noise_clip, args.noise_clip)
            print(noise.size())
            next_action = (self.actor_target(next_state) + noise)
            next_action = next_action.clamp(-self.max_action, self.max_action)

            # Compute target Q-value:
            target_Q1 = self.critic_1_target(next_state, next_action)
            target_Q2 = self.critic_2_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + ((1 - done) * args.gamma * target_Q).detach()

            # Optimize Critic 1:
            current_Q1 = self.critic_1(state, action)
            TD_errors = (target_Q - current_Q1)
            # print("TD errors", TD_errors)

            zero_tensor = torch.zeros(TD_errors.shape).to(device)
            if self.prioritized:
                # Compute critic loss
                weighted_TD_errors = torch.mul(TD_errors, ISWeights)
                loss_Q1 = F.mse_loss(weighted_TD_errors, zero_tensor)
            else:
                loss_Q1 = F.mse_loss(TD_errors, zero_tensor)
            # loss_Q1 = F.mse_loss(current_Q1, target_Q)
            self.critic_1_optimizer.zero_grad()
            loss_Q1.backward()
            self.critic_1_optimizer.step()
            self.writer.add_scalar('Loss/Q1_loss', loss_Q1, global_step=self.num_critic_update_iteration)
            if self.prioritized:
                # new_priorities = np.abs(critic_loss.item() + 1e-6)

                abs_errors = np.abs((target_Q - current_Q1).cpu().detach().numpy())
                print("样本损失绝对值", abs_errors)
                # print("样本损失值数量",len(new_priorities))
                # abs_error_list.append(new_priorities)
                # max_error=max(abs_error_list)
                # new_priorities=new_priorities/max_error
                # print("当前ab_error", critic_loss.item())
                # print("____________________",normalized_loss)

                self.memory.batch_update(tree_idx, abs_errors)

            # Optimize Critic 2:
            current_Q2 = self.critic_2(state, action)
            loss_Q2 = F.mse_loss(current_Q2, target_Q)
            self.critic_2_optimizer.zero_grad()
            loss_Q2.backward()
            self.critic_2_optimizer.step()
            self.writer.add_scalar('Loss/Q2_loss', loss_Q2, global_step=self.num_critic_update_iteration)
            # Delayed policy updates:
            if i % args.policy_delay == 0:
                # Compute actor loss:
                actor_loss = - self.critic_1(state, self.actor(state)).mean()

                # Optimize the actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()
                self.writer.add_scalar('Loss/actor_loss', actor_loss, global_step=self.num_actor_update_iteration)

                # soft update three target_network
                soft_update(self.actor_target, self.actor, args.tau)
                soft_update(self.critic_1_target, self.critic_1, args.tau)
                soft_update(self.critic_2_target, self.critic_2, args.tau)


                self.num_actor_update_iteration += 1
        self.num_critic_update_iteration += 1
        self.num_training += 1

    def save(self, checkpoint_path):
        torch.save(self.actor.state_dict(), os.path.join(checkpoint_path, 'actor.pth'))
        torch.save(self.actor_target.state_dict(), os.path.join(checkpoint_path, 'actor_target.pth'))
        torch.save(self.critic_1.state_dict(), os.path.join(checkpoint_path, 'critic_1.pth'))
        torch.save(self.critic_1_target.state_dict(), os.path.join(checkpoint_path, 'critic_1_target.pth'))
        torch.save(self.critic_2.state_dict(), os.path.join(checkpoint_path, 'critic_2.pth'))
        torch.save(self.critic_2_target.state_dict(), os.path.join(checkpoint_path, 'critic_2_target.pth'))
        print("====================================")
        print("Model has been saved...")
        print("====================================")

    def load(self, checkpoint_path):
        self.actor.load_state_dict(torch.load(os.path.join(checkpoint_path, 'actor.pth')))
        self.actor_target.load_state_dict(torch.load(os.path.join(checkpoint_path, 'actor_target.pth')))
        self.critic_1.load_state_dict(torch.load(os.path.join(checkpoint_path, 'critic_1.pth')))
        self.critic_1_target.load_state_dict(torch.load(os.path.join(checkpoint_path, 'critic_1_target.pth')))
        self.critic_2.load_state_dict(torch.load(os.path.join(checkpoint_path, 'critic_2.pth')))
        self.critic_2_target.load_state_dict(torch.load(os.path.join(checkpoint_path, 'critic_2_target.pth')))
        print("====================================")
        print("Model has been loaded...")
        print("====================================")

    # def save(self):
    #
    #     torch.save(self.actor.state_dict(), str(self.run_dir) + '/actor.pth')
    #     torch.save(self.actor_target.state_dict(), str(self.run_dir) + '/actor_target.pth')
    #     torch.save(self.critic_1.state_dict(), str(self.run_dir) + '/critic_1.pth')
    #     torch.save(self.critic_1_target.state_dict(), str(self.run_dir) + '/critic_1_target.pth')
    #     torch.save(self.critic_2.state_dict(), str(self.run_dir)+ '/critic_2.pth')
    #     torch.save(self.critic_2_target.state_dict(), str(self.run_dir) + '/critic_2_target.pth')
    #     print("====================================")
    #     print("Model has been saved...")
    #     print("====================================")

    # def load(self,directory1):
    #     self.actor.load_state_dict(torch.load(str(directory1) + '/actor.pth'))
    #     self.actor_target.load_state_dict(torch.load(str(directory1) + '/actor_target.pth'))
    #     self.critic_1.load_state_dict(torch.load(str(directory1)+ '/critic_1.pth'))
    #     self.critic_1_target.load_state_dict(torch.load(str(directory1) + '/critic_1_target.pth'))
    #     self.critic_2.load_state_dict(torch.load(str(directory1) + '/critic_2.pth'))
    #     self.critic_2_target.load_state_dict(torch.load(str(directory1) + '/critic_2_target.pth'))
    #     print("====================================")
    #     print("model has been loaded...")
    #     print("====================================")
