from datetime import datetime
import os
import glob
import numpy as np
import torch
from matplotlib import pyplot as plt

from Ddpg.DDPG import DDPG
from argss import args
from SUMO_ENVIRONMENT.sumo_env_two_actions_one import *
from TD3.TD_3 import TD3
from create_result import create_result
from draw_fd.read_xml import read_XML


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


def main(RL_algorithm, select, directory1, prioritized=False):
    env = SumoEnv()
    if args.seed:
        env.seed(args.random_seed)
        torch.manual_seed(args.random_seed)
        np.random.seed(args.random_seed)

    state_dim = len(env.observation_space.sample())
    action_dim = len(env.action_space.sample())
    max_action = 1.

    run_dir = create_result(RL_algorithm, directory1)

    env_name = "SUMO_ENVIRONMENT"

    #### create new log file for each run
    log_dir = "{}_logs".format(RL_algorithm)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    log_dir = log_dir + '/' + env_name + '/'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    directory = "{}_preTrained".format(RL_algorithm)
    if not os.path.exists(directory):
        os.makedirs(directory)

    directory = directory + '/' + env_name + '/'
    if not os.path.exists(directory):
        os.makedirs(directory)
    # 使用glob模块匹配文件名
    log_train_files = glob.glob(os.path.join(log_dir, '*_log_*'))
    # 使用glob模块匹配文件名
    log_test_files = glob.glob(os.path.join(log_dir, '*_test_*'))
    # 打印匹配到的文件数量
    print("指定文件夹下包含'_log_'的文件数量为:", len(log_train_files))
    print("指定文件夹下包含'_test_'的文件数量为:", len(log_test_files))
    log_f_name = log_dir + '/{}_'.format(RL_algorithm) + env_name + "_log_" + str(len(log_train_files) + 1) + ".csv"
    # log_out_name = log_dir + '/{}_'.format(RL_algorithm) + env_name + "_test_" + str(len(log_test_files)+1) + ".csv"
    #### get number of log files in log directory
    if select == 'Train':
        print("current logging run number for " + env_name + " : ", len(log_train_files) + 1)
        print("logging at : " + log_f_name)
    elif select == 'Test':
        print("current logging run number for " + env_name + " : ", len(log_test_files) + 1)
        # print("test log at:" + log_out_name)

    ################### checkpointing ###################
    run_num_pretrained = 0  #### change this to prevent overwriting weights in same env_name folder

    checkpoint_path = directory + "{}_{}_{}.pth".format(RL_algorithm, env_name, run_num_pretrained)
    print("save checkpoint path : " + checkpoint_path)
    #####################################################
    max_ep_len = int(env.simulation_time / env.aggregation_time)  # max timesteps in one episode
    max_training_timesteps = int(max_ep_len * 400)  # break training loop if timeteps > max_training_timesteps
    update_timestep = max_ep_len * 10  # update policy every n timesteps
    print_freq = max_ep_len * 10  # print avg reward in the interval (in num timesteps)
    log_freq = max_ep_len * 2  # log avg reward in the interval (in num timesteps)
    save_model_freq = int(max_ep_len * 20)  # save model frequency (in num timesteps)
    capacity = max_training_timesteps
    #####################################################

    if RL_algorithm == 'TD3':

        if select == 'Train':
            agent = TD3(state_dim, action_dim, max_action, capacity, prioritized, run_dir, True, max_training_timesteps)
        else:
            agent = TD3(state_dim, action_dim, max_action, capacity, prioritized, run_dir, False,
                        max_training_timesteps)
    elif RL_algorithm == 'DDPG':

        if select == 'Train':
            agent = DDPG(state_dim, action_dim, max_action, capacity, prioritized, run_dir, True,
                         max_training_timesteps)
        else:
            agent = DDPG(state_dim, action_dim, max_action, capacity, prioritized, run_dir, False,
                         max_training_timesteps)

    print("--------------------------------------------------------------------------------------------")
    print("======当前{}保存网络损失在{}====".format(RL_algorithm, run_dir))
    print("max training timesteps : ", max_training_timesteps)
    print("max timesteps per episode : ", max_ep_len)
    print("model saving frequency : " + str(save_model_freq) + " timesteps")
    print("log frequency : " + str(log_freq) + " timesteps")
    print("printing average reward over episodes in last : " + str(print_freq) + " timesteps")
    print("--------------------------------------------------------------------------------------------")
    print("state space dimension : ", state_dim)
    print("action space dimension : ", action_dim)
    print("--------------------------------------------------------------------------------------------")

    if select == 'Test':
        # logging file
        # log_f = open(log_out_name, "w+")
        # log_f.write('episode,timestep,reward,avg_control_density,timeloss,fuel_consumption\n')
        agent.load(directory)
        for ep in range(1, args.test_iteration + 1):
            ep_reward = 0
            state = env.reset()
            ep_reward_effiency = 0
            ep_reward_safety = 0
            for t in range(1, max_ep_len + 1):
                # last_action = agent.get_last_action()
                # if last_action is not None:
                #     print(f"The last action taken was {last_action}")
                # else:
                #     print("No last action recorded.")
                action = agent.select_action(state)
                # next_state, reward, reward_effiency, reward_safety, done, info = env.step(action, last_action,
                #                                                                           RL_algorithm, True)
                next_state, reward, done, info = env.step(action,
                                                                                          RL_algorithm, True)

                # ep_reward_effiency += reward_effiency
                # ep_reward_safety += reward_safety
                ep_reward += reward
                env.render()
                # log_f.write('{},{},{},{},{},{}\n'.format(ep, t, reward,state[0],state[2],state[1]))
                # log_f.flush()
                if done:
                    break

            print('Episode: {} \t\t Reward: {}'.format(ep, round(ep_reward, 2)))

        env.close()
        # log_f.close()

    elif select == 'Train':
        # track total training time
        start_time = datetime.now().replace(microsecond=0)
        print("Started training at (GMT) : ", start_time)

        print("============================================================================================")

        # logging file
        log_f = open(log_f_name, "w+")
        log_f.write('episode,timestep,reward\n')

        # printing and logging variables
        print_running_reward = 0
        print_running_episodes = 0

        log_running_reward = 0
        log_running_episodes = 0

        time_step = 0
        i_episode = 0

        print("====================================")
        print("Collection Experience...")
        print("====================================")

        reward_history = []
        average_reward = []
        total_step = 0
        while time_step <= max_training_timesteps:
            state = env.reset()
            current_ep_reward = 0
            current_ep_reward_effiency = 0
            current_ep_reward_safety = 0
            traveltime = 'meanTravelTime='
            for t in range(1, max_ep_len + 1):
                # last_action = agent.get_last_action()
                # if last_action is not None:
                #     print(f"The last action taken was {last_action}")
                # else:
                #     print("No last action recorded.")
                action = agent.select_action(state)

                print("动作值", action)

                action = np.round(action, 4)
                # print("当前动作值___________________________________", action)

                # next_state, reward, reward_effiency, reward_safety, done, info = env.step(action, last_action,
                #                                                                           RL_algorithm, False)
                next_state, reward,  done, info = env.step(action,
                                                                                        RL_algorithm, False)
                agent.store_transition(state, next_state, action, reward, np.float64(done))
                time_step += 1
                current_ep_reward += reward
                # current_ep_reward_effiency += reward_effiency
                # current_ep_reward_safety += reward_safety
                if time_step % update_timestep == 0:
                    print("开始更新---------")
                    if RL_algorithm == 'DDPG':
                        agent.update()
                    elif RL_algorithm == 'TD3':
                        agent.update(10)
                    # log in logging file
                # if time_step % log_freq == 0:
                #     # log average reward till last episode
                #     log_avg_reward = log_running_reward / log_running_episodes
                #     log_avg_reward = round(log_avg_reward, 4)
                #
                #     log_f.write('{},{},{}\n'.format(i_episode, time_step, log_avg_reward))
                #     log_f.flush()
                #
                #     log_running_reward = 0
                #     log_running_episodes = 0
                # if time_step % print_freq == 0:
                #     # print average reward till last episode
                #     print_avg_reward = print_running_reward / print_running_episodes
                #     print_avg_reward = round(print_avg_reward, 2)
                #
                #     print("Episode : {} \t\t Timestep : {} \t\t Average Reward : {}".format(i_episode, time_step,
                #                                                                             print_avg_reward))
                #
                #     print_running_reward = 0
                #     print_running_episodes = 0

                # save model weights
                if time_step % save_model_freq == 0:
                    print(
                        "--------------------------------------------------------------------------------------------")
                    print("saving model at : " + checkpoint_path)
                    agent.save(directory)
                    print("model saved")
                    print("Elapsed Time  : ", datetime.now().replace(microsecond=0) - start_time)
                    print(
                        "--------------------------------------------------------------------------------------------")
                # break; if the episode is over
                if done:
                    break
            env.close()

            try:
                fname = r'C:\Users\wangy\Desktop\Lane_drop_pro\configuration\output_sumo.xml'
                with open(fname, 'r') as f:  # 打开文件
                    lines = f.readlines()  # 读取所有行
                    last_line = lines[-2]  # 取最后一行
                nPos = last_line.index(traveltime)
                aat_tempo = float(last_line[nPos + 16:nPos + 21])
                print('Average travel time: %.4f' % aat_tempo)

                file_path = r'C:\Users\wangy\Desktop\Lane_drop_pro\configuration\lane_out.xml'
                lane_id = ['E3_0', 'E3_1']
                for id in lane_id:
                    # 提取 laneDensity 数据
                    x_data = read_XML(file_path, ".//edge", ".//lane", "laneDensity", id)
                    x_data = np.array([float(x) for x in x_data])

                    # 提取 speed 数据
                    y_data = read_XML(file_path, ".//edge", ".//lane", "speed", id)
                    y_data = np.array([float(y) for y in y_data])

                    # 对 y_data 进行处理
                    y_data = y_data * 3.6 * x_data

                    # 调用绘图函数
                    plot_data(x_data, y_data, id)


            except Exception as e:
                print(f"解析XML文件时出错: {e}")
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
