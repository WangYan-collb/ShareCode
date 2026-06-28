import os
import glob
import time
from pathlib import Path
from datetime import datetime

import torch
import numpy as np

import gym
from PPO_clipped import *
from SUMO_ENVIRONMENT.sumo_env_two_actions import *



def plot_data(x_data, y_data, id):
    # 创建一个新的图形窗口
    plt.figure()

    # 绘制散点图
    plt.scatter(x_data, y_data, s=10, c='b', marker='o')

    # 添加标题和轴标签
    plt.title('{}_Density flow'.format(id))
    plt.xlabel('Density')
    plt.ylabel('flow')

    # 显示图例
    plt.legend(['Data'])

    # 显示图形
    plt.show()


################################### Training ###################################
def train():
    print("============================================================================================")
    times=400
    ####### initialize environment hyperparameters ######
    env_name = "SUMO_ENVIRONMENT_NEW_plus"

    has_continuous_action_space = True  # continuous action space; else discrete
    env = SumoEnv()

    # state space dimension
    state_dim = len(env.observation_space.sample())
    # state_dim = env.observation_space.shape[0]

    # action space dimension
    if has_continuous_action_space:
        action_dim = len(env.action_space.sample())
        # action_dim = env.action_space.shape[0]
    else:
        action_dim = env.action_space.n

    max_ep_len = int(env.simulation_time / env.aggregation_time)  # max timesteps in one episode
    max_training_timesteps = int(max_ep_len * times)  # break training loop if timeteps > max_training_timesteps

    print_freq = max_ep_len * 5  # print avg reward in the interval (in num timesteps)
    log_freq = max_ep_len * 2  # log avg reward in the interval (in num timesteps)
    save_model_freq = int(max_ep_len * times/10)  # save model frequency (in num timesteps)

    action_std = 0.6  # starting std for action distribution (Multivariate Normal)

    min_action_std = 0.01  # minimum action_std (stop decay after action_std <= min_action_std)
    action_std_decay_rate = (action_std-min_action_std)/int(times-100)  # linearly decay action_std (action_std = action_std - action_std_decay_rate)
    action_std_decay_freq = int(max_ep_len*3)  # action_std decay frequency (in num timesteps)
    #####################################################

    ## Note : print/log frequencies should be > than max_ep_len

    ################ PPO_weight hyperparameters ################
    update_timestep = max_ep_len * 10 # update policy every n timesteps
    K_epochs = 100  # update policy for K epochs in one PPO_weight update

    eps_clip = 0.1  # clip parameter for PPO_weight
    gamma = 0.99  # discount factor

    # lr_actor = 0.0002  # learning rate for actor network
    # lr_critic = 0.001  # learning rate for critic network
    lr_actor = 0.0001  # learning rate for actor network
    lr_critic = 0.0005  # learning rate for critic network

    random_seed = 0  # set random seed if required (0 = no random seed)
    #####################################################

    # print("training environment name : " + env_name)

    ###################### logging ######################

    #### log files for multiple runs are NOT overwritten
    output_root = Path("outputs")
    log_dir = output_root / "PPO_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_dir = log_dir / env_name
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    #### get number of log files in log directory
    run_num = 0
    current_num_files = next(os.walk(log_dir))[2]
    run_num = len(current_num_files)

    #### create new log file for each run
    log_f_name = log_dir / ('PPO_' + env_name + "_log_" + str(run_num) + ".csv")

    print("current logging run number for " + env_name + " : ", run_num)
    print("logging at : " + log_f_name)
    #####################################################

    ################### checkpointing ###################
    run_num_pretrained = 1  #### change this to prevent overwriting weights in same env_name folder

    directory = output_root / "PPO_preTrained"
    if not os.path.exists(directory):
        os.makedirs(directory)

    directory = directory / env_name
    if not os.path.exists(directory):
        os.makedirs(directory)

    checkpoint_path = directory / "PPO_{}_{}_{}.pth".format(env_name, random_seed, run_num_pretrained)
    print("save checkpoint path : " + str(checkpoint_path))
    #####################################################

    ############# print all hyperparameters #############
    print("--------------------------------------------------------------------------------------------")
    print("max training timesteps : ", max_training_timesteps)
    print("max timesteps per episode : ", max_ep_len)
    print("model saving frequency : " + str(save_model_freq) + " timesteps")
    print("log frequency : " + str(log_freq) + " timesteps")
    print("printing average reward over episodes in last : " + str(print_freq) + " timesteps")
    print("--------------------------------------------------------------------------------------------")
    print("state space dimension : ", state_dim)
    print("action space dimension : ", action_dim)
    print("--------------------------------------------------------------------------------------------")
    if has_continuous_action_space:
        print("Initializing a continuous action space policy")
        print("--------------------------------------------------------------------------------------------")
        print("starting std of action distribution : ", action_std)
        print("decay rate of std of action distribution : ", action_std_decay_rate)
        print("minimum std of action distribution : ", min_action_std)
        print("decay frequency of std of action distribution : " + str(action_std_decay_freq) + " timesteps")
    else:
        print("Initializing a discrete action space policy")
    print("--------------------------------------------------------------------------------------------")
    print("PPO_weight update frequency : " + str(update_timestep) + " timesteps")
    print("PPO_weight K epochs : ", K_epochs)
    print("PPO_weight epsilon clip : ", eps_clip)
    print("discount factor (gamma) : ", gamma)
    print("--------------------------------------------------------------------------------------------")
    print("optimizer learning rate actor : ", lr_actor)
    print("optimizer learning rate critic : ", lr_critic)
    if random_seed:
        print("--------------------------------------------------------------------------------------------")
        print("setting random seed to ", random_seed)
        torch.manual_seed(random_seed)
        env.seed(random_seed)
        np.random.seed(random_seed)
    #####################################################

    print("============================================================================================")

    ################# training procedure ################

    # initialize a PPO_weight agent
    ppo_agent = PPO(state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, has_continuous_action_space,
                    action_std)

    # track total training time
    start_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)

    print("============================================================================================")

    # logging file
    log_f = open(log_f_name, "w+")
    log_f.write('episode,timestep,reward,reward_effiency,reward_safety\n')

    # printing and logging variables
    print_running_reward = 0
    print_running_episodes = 0

    log_running_reward = 0
    log_running_episodes = 0

    time_step = 0
    i_episode = 0

    # training loop
    while time_step <= max_training_timesteps:

        state = env.reset()
        print(state)
        # print(len(state))
        current_ep_reward = 0
        current_ep_reward_effiency = 0
        current_ep_reward_safety = 0

        traveltime = 'meanTravelTime='
        # state_tensor = torch.tensor(state, dtype=torch.float32)  # Shape: 30x17
        # state_feature_extractor = TransformerFeatureExtractor(17, 17, 17)
        # state_tensor = state_tensor.unsqueeze(0)  # 1x30x17
        # state_features = state_feature_extractor(state_tensor)  # Output should be 1x17
        # print(state_features)
        #
        # state = state_features.squeeze().tolist()  # Shape: 17

        for t in range(1, max_ep_len + 1):
            # select action with policy
            action = ppo_agent.select_action(state)
            print("所选的动作值为",action)
            state, reward,  done, _ = env.step(action,  'PPO_weight', False)
            print(" =================",done)
            print(" =================", state)

            print(" =================", action)
            print(" =================", reward)

            ppo_agent.buffer.rewards.append(reward)
            ppo_agent.buffer.is_terminals.append(done)
            # ppo_agent.store_transition(state_features, action, reward_value_array , next_state_features, done)
            # state=next_state
            time_step += 1
            current_ep_reward += np.mean(np.array(reward))
            # current_ep_reward_effiency +=np.mean(np.array(reward_effiency))
            # current_ep_reward_safety += np.mean(np.array(reward_safety))
            # update PPO_weight agent
            if time_step % update_timestep == 0:
                ppo_agent.update()

            # if continuous action space; then decay action std of ouput action distribution
            if has_continuous_action_space and time_step % action_std_decay_freq == 0:
                ppo_agent.decay_action_std(action_std_decay_rate, min_action_std)

            # save model weights
            if time_step % save_model_freq == 0:
                print(
                    "--------------------------------------------------------------------------------------------")
                print("saving model at : " + str(checkpoint_path))
                ppo_agent.save(checkpoint_path)
                print("model saved")
                print("Elapsed Time  : ", datetime.now().replace(microsecond=0) - start_time)
                print(
                    "--------------------------------------------------------------------------------------------")

            # break; if the episode is over
            if done:
                break
                # XML文件路径
        env.close()

        print_running_reward += current_ep_reward
        print_running_episodes += 1

        log_running_reward += current_ep_reward
        log_running_episodes += 1
        current_ep_reward = round(current_ep_reward, 4)
        current_ep_reward_effiency = round(current_ep_reward_effiency, 4)
        current_ep_reward_safety = round(current_ep_reward_safety, 4)

        log_f.write('{},{},{},{},{}\n'.format(i_episode, time_step, current_ep_reward, current_ep_reward_effiency,
                                              current_ep_reward_safety))
        log_f.flush()
        i_episode += 1

    log_f.close()
    env.close()

    # print total training time
    print("============================================================================================")
    end_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)
    print("Finished training at (GMT) : ", end_time)
    print("Total training time  : ", end_time - start_time)
    print("============================================================================================")


if __name__ == '__main__':
    train()
