import numpy as np

from tensorboardX import SummaryWriter
from torch import optim
import torch.nn.functional as F
import math

from Ddpg.buffer import Replay_buffer
# from Ddpg.create_result import create_result
from argss import *
from Ddpg.random_process import OrnsteinUhlenbeckProcess, GaussianNoise
from Ddpg.model import Actor, Critic
from util import to_tensor, to_numpy
from Ddpg.tree import Memory

device = 'cuda' if torch.cuda.is_available() else 'cpu'
################################## set device ##################################
print("============================================================================================")
env_name='SUMO'
run=0
# set device to cpu or cuda
device = torch.device('cpu')
if (torch.cuda.is_available()):
    device = torch.device('cuda:0')
    torch.cuda.empty_cache()
    print("Device set to : " + str(torch.cuda.get_device_name(device)))
else:
    print("Device set to : cpu")
print("============================================================================================")

def hard_update(target, source):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(param.data)


def soft_update(target, source, tau):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(
            target_param.data * (1.0 - tau) + param.data * tau
        )


class DDPG(object):

    def __init__(self, state_dim, action_dim, max_action, memory_size, prioritized,run_dir,Is_training,epsilon):
        net_cfg = {
            'hidden1': args.hidden1,
            'hidden2': args.hidden2,
            'init_w': args.init_w
        }
        self.last_action = None  # 用于记录上一步的动作
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.actor = Actor(state_dim, action_dim, max_action, **net_cfg).to(device)
        self.actor_target = Actor(state_dim, action_dim, max_action, **net_cfg).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=args.policyrate)
        self.memory_size = memory_size
        self.critic = Critic(state_dim, action_dim, **net_cfg).to(device)
        self.critic_target = Critic(state_dim, action_dim, **net_cfg).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        # self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=args.rate)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), weight_decay=1e-2)
        ########是否使用优先经验回访技术
        self.prioritized = prioritized
        if self.prioritized:
            # self.replay_buffer = PER_buffer.PrioritizedReplayBuffer(self.memory_size, self.prioritized_replay_alpha)
            self.replay_buffer = Memory(self.memory_size)
        else:
            self.replay_buffer = Replay_buffer(self.memory_size)

        self.run_dir = run_dir

        self.writer = SummaryWriter(str(self.run_dir))

        self.x = np.linspace(-5, 5, 10000)

        self.num_critic_update_iteration = 0
        self.num_actor_update_iteration = 0

        self.num_training = 0
        self.is_training = Is_training

        self.sigma = args.sigma  # 高斯噪声的标准差，均值设为0

        # Hyper-parameters #经验池
        self.batch_size = args.batch_size
        self.tau = args.tau
        self.discount = args.gamma

        # 选择使用ou噪声增加探索效果
        self.random_process = OrnsteinUhlenbeckProcess(size=action_dim, theta=args.ou_theta, mu=args.ou_mu,
                                                       sigma=args.ou_sigma)
        self.noise = GaussianNoise(action_dim)
        self.std_dev = 0.2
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
            s=np.array(s)
            s_=np.array(s_)
            s = s.reshape(1, -1)
            s_ = s_.reshape(1, -1)
            a = a.reshape(1, -1)
            # a_float64_array = a_float64_array.reshape(1, -1)
            r = r.reshape(1, -1)
            done = done.reshape(1, -1)
            transition = np.concatenate((s, s_, a, r, done), axis=1)
            print(transition)
            # transition = np.vstack((s, s_, a_float64_array, r, done))
            # transition = np.vstack(
            #     (s.reshape(1, -1), s_.reshape(1, -1), a.reshape(1, -1), np.array([[r]]), np.array([[done]])))
            # transition = np.vstack((s, s_, a_float64, r, done))
            self.replay_buffer.store(transition)  # have high priority for newly arrived transition
        else:  # random replay
            self.replay_buffer.push((s, s_, a, r, done))


    def get_last_action(self):
        return self.last_action

    def select_action(self, state,decay_epsilon=True):
        state = torch.tensor(state.reshape(1, -1)).float().to(device)
        action = self.actor(state).cpu().data.numpy().flatten()

        action += self.is_training * max(self.epsilon, 0.00001) * np.random.normal(0, 0.35, size=self.action_dim)
        if decay_epsilon:
            self.epsilon -= self.depsilon
        action = action.clip(-self.max_action, self.max_action)
        self.last_action = action  # 记录当前步的动作
        return action


    def update(self):
        print("=================================开始更新=======================================================")
        abs_error_list = []
        for it in range(args.update_iteration):
            # Sample replay Buffer_one
            if self.prioritized:
                tree_idx, batch_memory, ISWeights = self.replay_buffer.sample(self.batch_size)
                # We do this since each weight will squared in MSE loss
                ISWeights = np.sqrt(ISWeights)

                ISWeights = torch.tensor(ISWeights, dtype=torch.float32).to(device)

                # print("树的标记",tree_idx)
                # print("重要性采样因子",ISWeights)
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
                r = r.reshape(-1, 1)

                d = np.array(d)
                d = d.reshape(-1, 1)

                state = to_tensor(x).to(device)
                action = to_tensor(u).to(device)
                next_state = to_tensor(y).to(device)
                done = to_tensor(1 - d).to(device)
                print("done", done)
                reward = to_tensor(r).to(device)
                print("reward", reward)

            else:
                x, y, u, r, d = self.replay_buffer.sample(self.batch_size)
                state = to_tensor(x).to(device)
                action = to_tensor(u).to(device)
                next_state = to_tensor(y).to(device)
                done = to_tensor(1 - d).to(device)
                reward = to_tensor(r).to(device)

                # print(state)
                # print(state.size())
                # print(next_state.size())
                # print(d)

            print(state)
            print(state.size())
            print(state.size())
            print(next_state.size())
            print(action)
            print(action.size())
            print(d)
            # Compute the target Q value
            target_Q = self.critic_target([next_state, self.actor_target(next_state)])
            print("Target_Q", target_Q)
            # target_Q.volatile = False
            target_Q = reward + (
                    done * args.gamma * target_Q).detach()  #################################################################

            # Get current Q estimate
            current_Q = self.critic([state, action])
            print("current_Q", current_Q)
            print("Target_Q-----------------", target_Q)
            # print("当前值",current_Q)
            # print("目标值", target_Q)
            TD_errors = (target_Q - current_Q)
            print("TD errors", TD_errors)

            # Create a zero tensor
            zero_tensor = torch.zeros(TD_errors.shape).to(device)

            if self.prioritized:
                # Compute critic loss, MSE of weighted TD_r
                weighted_TD_errors = torch.mul(TD_errors, ISWeights)
                print("weighted_TD_errors", weighted_TD_errors)
                critic_loss = F.mse_loss(weighted_TD_errors, zero_tensor)
            else:
                critic_loss = F.mse_loss(TD_errors, zero_tensor)
            self.writer.add_scalar('Loss/critic_loss', critic_loss, global_step=self.num_critic_update_iteration)

            if self.prioritized:
                abs_errors = np.abs(TD_errors.cpu().detach().numpy())
                print("abs_errors", abs_errors)
                self.replay_buffer.batch_update(tree_idx, abs_errors)

            # Optimize the critic
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

            # Compute actor loss
            actor_loss = -self.critic([state, self.actor(state)]).mean()
            self.writer.add_scalar('Loss/actor_loss', actor_loss, global_step=self.num_actor_update_iteration)

            # Optimize the actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # Update the frozen target models
            soft_update(self.critic, self.critic_target, args.tau)
            soft_update(self.actor, self.actor_target, args.tau)

            self.num_actor_update_iteration += 1
            self.num_critic_update_iteration += 1

    def save(self, checkpoint_path):
        torch.save(self.actor.state_dict(), os.path.join(checkpoint_path, 'actor.pth'))
        torch.save(self.actor_target.state_dict(), os.path.join(checkpoint_path, 'actor_target.pth'))
        torch.save(self.critic.state_dict(), os.path.join(checkpoint_path, 'critic.pth'))
        torch.save(self.critic_target.state_dict(), os.path.join(checkpoint_path, 'critic_target.pth'))
        print("====================================")
        print("Model has been saved...")
        print("====================================")

    def load(self, checkpoint_path):
        self.actor.load_state_dict(torch.load(os.path.join(checkpoint_path, 'actor.pth')))
        self.actor_target.load_state_dict(torch.load(os.path.join(checkpoint_path, 'actor_target.pth')))
        self.critic.load_state_dict(torch.load(os.path.join(checkpoint_path, 'critic.pth')))
        self.critic_target.load_state_dict(torch.load(os.path.join(checkpoint_path, 'critic_target.pth')))
        print("====================================")
        print("Model has been loaded...")
        print("====================================")
    # def save(self):
    #     torch.save(self.actor.state_dict(), str(self.run_dir) + '/actor.pth')
    #     torch.save(self.actor_target.state_dict(), str(self.run_dir) + '/actor_target.pth')
    #     torch.save(self.critic.state_dict(), str(self.run_dir) + '/critic.pth')
    #     torch.save(self.critic_target.state_dict(), str(self.run_dir) + '/critic_target.pth')
    #     print("====================================")
    #     print("Model has been saved...")
    #     print("====================================")
    #
    # def load(self,directory):
    #     self.actor.load_state_dict(torch.load(str(directory) + '/actor.pth'))
    #     self.actor_target.load_state_dict(torch.load(str(directory) + '/actor_target.pth'))
    #     self.critic.load_state_dict(torch.load(str(directory) + '/critic.pth'))
    #     self.critic_target.load_state_dict(torch.load(str(directory) + '/critic_target.pth'))
    #     print("====================================")
    #     print("model has been loaded...")
    #     print("====================================")
