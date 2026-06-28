import argparse
import os

import torch
###公共部分
parser = argparse.ArgumentParser()
parser.add_argument('--mode', default='train', type=str)  # mode = 'train' or 'test'
parser.add_argument("--env_name", default="Sumo_env")
parser.add_argument('--max_episode', default=600, type=int)  # num of games
parser.add_argument('--test_iteration', default=1, type=int)
parser.add_argument('--tau', default=0.005, type=float)  # target smoothing coefficient
parser.add_argument('--gamma', default=0.98, type=float, help='')

parser.add_argument('--batch_size', default=32, type=int, help='minibatch size')
parser.add_argument('--capacity', default=8000, type=int)  # replay Buffer_one size
parser.add_argument('--learning_rate', default=1e-4, type=float)
parser.add_argument('--policyrate', default=1e-4, type=float)

parser.add_argument('--rate', default=0.001, type=float)

parser.add_argument('--hidden1', default=400, type=int)
parser.add_argument('--hidden2', default=300, type=int)
parser.add_argument('--init_w', default=0.003, type=int)

parser.add_argument('--seed', default=False, type=bool)
parser.add_argument('--random_seed', default=9527, type=int)

# optional parameters
#################################TD3
parser.add_argument('--policy_noise', default=0.2, type=float)
parser.add_argument('--noise_clip', default=0.5, type=float)
parser.add_argument('--policy_delay', default=3, type=int)
parser.add_argument('--exploration_noise', default=0.35, type=float)
parser.add_argument('--update_iteration', default=10, type=int)
###########################################################


parser.add_argument('--sample_frequency', default=2000, type=int)
parser.add_argument('--render', default=False, type=bool)  # show UI or not

parser.add_argument('--log_interval', default=50, type=int)  #

parser.add_argument('--load', default=False, type=bool)  # load model

parser.add_argument('--print_log', default=50, type=int)


parser.add_argument('--epsilon', default=4000, type=int, help='linear decay of exploration policy')

#ou parameters
parser.add_argument('--ou_theta', default=0.15, type=float)
parser.add_argument('--ou_mu', default=0.0, type=float)
parser.add_argument('--ou_sigma', default=0.2, type=float)
parser.add_argument('--sigma', default=1, type=float)
parser.add_argument('--warmup', default=100, type=int, help='time without training but only filling the replay memory')

parser.add_argument('--PolicyUp', type=int, default=500)
args, _unknown_args = parser.parse_known_args()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
