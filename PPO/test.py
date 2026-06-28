import os
import glob
import time
from pathlib import Path
from datetime import datetime

import torch
import numpy as np

import gym
# import roboschool

from ppo_beta_transformer import PPO
from SUMO_ENVIRONMENT.sumo_env_two_actions import *


#################################### Testing ###################################
def test():
    print("============================================================================================")

    ################## hyperparameters ##################

    # env_name = "CartPole-v1"
    # has_continuous_action_space = False
    # max_ep_len = 400
    # action_std = None

    # env_name = "LunarLander-v2"
    # has_continuous_action_space = False
    # max_ep_len = 300
    # action_std = None

    # env_name = "BipedalWalker-v2"
    # has_continuous_action_space = True
    # max_ep_len = 1500           # max timesteps in one episode
    # action_std = 0.1            # set same std for action distribution which was used while saving
    env = SumoEnv()
    env.seed(2024)
    env_name = "SUMO_ENVIRONMENT_NEW_plus"
    has_continuous_action_space = True
    max_ep_len =   int(env.sim_length)         # max timesteps in one episode
    action_std = 1e-7          # set same std for action distribution which was used while saving

    render = True              # render environment on screen
    frame_delay = 0             # if required; add delay b/w frames

    total_test_episodes = 1    # total num of testing episodes

    K_epochs = 80               # update policy for K epochs
    eps_clip = 0.2              # clip parameter for PPO_weight
    gamma = 0.98                # discount factor

    lr_actor = 0.0002           # learning rate for actor
    lr_critic = 0.001           # learning rate for critic

    #####################################################


    # # state space dimension
    # state_dim = env.observation_space.shape[0]

    # state space dimension
    state_dim = len(env.observation_space.sample())
    # state_dim = env.observation_space.shape[0]

    # action space dimension
    if has_continuous_action_space:
        action_dim = len(env.action_space.sample())
        # action_dim = env.action_space.shape[0]
    else:
        action_dim = env.action_space.n

    ###################### logging ######################

    # initialize a PPO_weight agent
    ppo_agent = PPO(state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, has_continuous_action_space, action_std)

    # preTrained weights directory

    random_seed = 0             #### set this to load a particular checkpoint trained on random seed
    run_num_pretrained = 1     #### set this to load a particular checkpoint num

    directory = Path("outputs") / "PPO_preTrained" / env_name
    checkpoint_path = directory / "PPO_{}_{}_{}.pth".format(env_name, random_seed, run_num_pretrained)
    print("loading network from : " + str(checkpoint_path))

    ppo_agent.load(checkpoint_path)

    print("--------------------------------------------------------------------------------------------")

    test_running_reward = 0

    for ep in range(1, total_test_episodes+1):
        ep_reward = 0
        state = env.reset()
        env.seed(2024)
        ep_reward_effiency=0
        ep_reward_safety=0
        for t in range(1, max_ep_len+1):

            action = ppo_agent.select_action(state, deterministic=True, store=False)
            print("所选的动作值为", action)
            state, reward, done, _ = env.step(action, 'PPO', True)

            ep_reward += reward
            # ep_reward += reward
            # ep_reward_effiency += reward_effiency
            # ep_reward_safety += reward_safety
            if render:
                env.render()
                time.sleep(frame_delay)

            if done:
                break

        ppo_agent.buffer.clear()

        test_running_reward +=  ep_reward
        print('Episode: {} \t\t Reward: {}'.format(ep, round(ep_reward, 2)))
        ep_reward = 0

    env.close()

    print("============================================================================================")

    avg_test_reward = test_running_reward / total_test_episodes
    avg_test_reward = round(avg_test_reward, 2)
    print("average test reward : " + str(avg_test_reward))

    print("============================================================================================")


if __name__ == '__main__':
    test()
