import re

import numpy as np
import csv
import random
import string
from math import sqrt

import gym
import torch
from gym import Env, spaces
from gym.spaces import Box, MultiDiscrete, Discrete
import numpy as np
import traci
from matplotlib import pyplot as plt
from numpy import float32


from SUMO_ENVIRONMENT.moving_bottleneck import moving_bottleneck
# from draw_fd.curve_fit import process_data
from rl_utilities.reward_functions import accu_density
from simulation_utilities.road import *
from simulation_utilities.setup import *
from SUMO_ENVIRONMENT.calculate_index import *
from SUMO_ENVIRONMENT.create_flow3 import *
from SUMO_ENVIRONMENT.get_flowinfo import *


class SumoEnv(Env):

    def __init__(self):
        import openpyxl

        # 创建一个新的 Excel 工作簿
        self.wb = openpyxl.Workbook()
        # 激活工作表
        self.ws = self.wb.active

        # 设置表头
        self.ws['A1'] = '下游单步通过车辆数'
        self.ws['B1'] = '瓶颈区域平均密度'
        self.ws['C1'] = '瓶颈区平均速度'
        self.ws['D1'] = '瓶颈区域TTC'
        self.ws['E1'] = '瓶颈区1车道排队长度'
        self.ws['F1'] = '瓶颈区2车道排队长度'
        self.ws['G1'] = '上游1车道排队长度'
        self.ws['H1'] = '上游2车道排队长度'
        self.ws['I1'] = '限速值'
        self.ws['J1'] = '发车间隔'
        self.ws['K1'] = '控制位置'
        # # 获取当前文件的绝对路径
        # current_file_path = os.path.abspath(__file__)
        #
        # # 获取项目根目录（假设 'ppo' 和 'configuration' 同属一个根目录）
        # project_root = os.path.dirname(current_file_path)  # 当前在 ppo 目录下
        # project_root = os.path.dirname(project_root)  # 回溯到项目根目录
        #
        # # 拼接文件路径
        # file_path = os.path.join(project_root, 'configuration', 'new_config','lane_out.xml')
        #
        # # 调用函数并输出结果
        # mean_x, max_y, max_x = process_data(file_path)
        # print(f'平均 x 值: {mean_x}')
        # print(f'y 的最大值: {max_y}')
        # print(f'对应的 x 值: {max_x}')
        self.density_cri = 27  # veh/km
        self.lane_count = 2


        self.total_row_num = 1
        self.existing_vehicle_ids = set()  # Use a set to keep track of existing vehicle IDs
        self.step_num = 1

        self.mindepart = 10
        self.departinterval = 5
        self.control_lane=4
        self.bottleneck_lane = 5  # 或者6
        self.ramp_lane = 1
        self.down_stream_lane = 4
        continuous_obs_spaces = [Box(low=0, high=1, dtype=np.float32) for _ in range(self.bottleneck_lane)]
        for _ in range(self.ramp_lane):
            continuous_obs_spaces.append(Box(low=0, high=1, dtype=np.float32))
        for _ in range(self.down_stream_lane):
            continuous_obs_spaces.append(Box(low=0, high=1, dtype=np.float32))
        # 瓶颈区域平均速度
        continuous_obs_spaces.append(Box(low=0, high=120, dtype=np.float32))
        # 假设位置信息的范围是 0 到最大值，最大值可以根据实际情况调整
        for _ in range(self.control_lane):
            continuous_obs_spaces.append(Box(low=0, high=10000, dtype=np.float32))

        # 定义 observation_space
        self.observation_space = spaces.Tuple(tuple(continuous_obs_spaces))

        # 定义连续动作的范围
        continuous_action_space0 = spaces.Box(low=0, high=1.0, dtype=np.float32)
        # 限速值
        continuous_action_space1 = spaces.Box(low=0, high=1.0, dtype=np.float32)
        # 可接受间隙
        continuous_action_space2 = spaces.Box(low=0, high=1.0, dtype=np.float32)
        # 控车位置
        self.action_space = spaces.Tuple(
            (continuous_action_space0, continuous_action_space1, continuous_action_space2))

        self.action_dim = len(self.action_space.sample())
        self.observation_dim = len(self.observation_space.sample())
        print(self.observation_dim)
        self.state = np.zeros(self.observation_dim)  # 三维 瓶颈区密度 刹车次数 是否拥堵

        self.vmax = 20
        self.minSpeed = 5
        self.action_ecoffient = 6
        self.k = (self.vmax - self.minSpeed) / self.action_ecoffient
        self.speed_limit = 0  # 120km/h    自由流速度

        # 设置仿真的长度
        self.simulation_time = 3600  # 仿真时长 3600
        self.aggregation_time = 30  # 1min
        self.sim_length = self.simulation_time / self.aggregation_time  # 240步

        # 设置寻找合适距离的两辆车 进行限速值 ，合适距离[s0-eta,s0+eta]
        self.Depart_end = 10
        self.s0 = 3
        self.eta = 1
        # 考虑奖励函数对应不同方面的奖励系数
        self.w1 = 0.7
        self.w2 = 0.02
        self.w3 = 0.18

        # 评价指标
        self.TET = 0
        self.TIT = 0
        self.max_output = 1600
        self.min_output = 1400
        self.max_end_output = 600
        self.min_end_output = 300

        self.detector_lane = ['13', '14', '15', '16', '17']
        self.ramp_detector = ['11']
        self.down_stream_detector = ['19', '20', '21', '22']
        # self.upstream_detector = ['12', '13']
        self.mean_speeds = []
        self.flows = []
        self.cvs_seg_time = []
        self.emissions_over_time = []
        for i in range(len(all_segments)):
            self.cvs_seg_time.append([])

    def step(self, action,  file1, test):
        flag = 0
        state_sequence = []
        action_sequence = []
        reward_sequence = []
        next_state_sequence = []
        reward_effiency_sequence = []
        reward_safety_sequence = []
        done_sequence=[]

        vehicles = []
        csv_file_path = r"{}.csv".format(file1)
        fieldnames = [
            'Travel Downstream Vehicle', 'Bottelneck travel Vehicle',
            'Bottleneck Avg Density', 'Network Avg Speed', 'Bottleneck Avg Speed',
            '瓶颈区车道1排队长度', '瓶颈区车道2排队长度', '瓶颈区车道3排队长度', '瓶颈区车道1排队车辆数',
            '瓶颈区车道2排队车辆数', '瓶颈区车道3排队车辆数', '上游车道1排队长度', '上游车道2排队长度',
            '上游车道1排队车辆数', '上游车道2排队车辆数', '限速值', '发车间隙']

        bottleneck_avg_speed = []

        bottleneck_avg_density = []
        bottleneck_avg_vehicle_TTC = []

        if self.sim_length <= 0:
            done = True

        else:
            done = False


        self.speed_limit = np.floor(action[0] * self.action_ecoffient) * self.k + self.minSpeed
        speed_new = self.speed_limit / 3.6  # 转换为m/s
        speed_new = np.around(speed_new, 3)

        mapped_value= (action[1] * (self.max_end_output - self.min_end_output)) + self.min_end_output
        end_value = (action[2] * (self.max_output - self.min_output)) + self.min_output
        print(mapped_value,end_value)
        print("==============准备的车辆限速值===========", speed_new)

        mv = moving_bottleneck()
        mv.start_position = mapped_value
        print("位置", mv.start_position)
        mv.end_position = end_value
        mv.lane_number = 4
        mv.controlled_edge = 'E1'
        mv.get_controlledarea_info()
        # print(mv.controlled_laneid)

        self.sim_length -= 1
        self.flag = False
        for i in range(self.aggregation_time):
            traci.simulationStep()

            lane_group_E4 = ['E4_0', 'E4_1']  # 假设你有两个车道
            expected_density = [25.81, 27.45]  # 对应每个车道的期望密度

            # 获取每个车道的平均密度并计算奖励
            reward_sum = 0
            for i, lane in enumerate(lane_group_E4):
                avg_density = get_bottleneck_lane_avg_density(lane, 1, 141)
                reward_sum += accu_density(avg_density, expected_density[i])  # 使用索引选择期望密度

            # 计算平均奖励
            num_lanes = len(lane_group_E4)
            if num_lanes > 0:
                average_reward = reward_sum / num_lanes
            else:
                average_reward = 0  # 避免除以零的情况

            reward_sequence.append(average_reward)

            # print(get_bottleneck_lane_avg_density('E4_0', 1, 141), 25.81)
            # print(get_bottleneck_lane_avg_density('E4_1', 1, 141), 27.45)
            # # print(get_bottleneck_avg_density('E4', 6, 1, 141), self.density_cri)
            # reward = accu_density(get_bottleneck_lane_avg_density('E4_0', 1, 141), 25.81) + accu_density(
            #     get_bottleneck_lane_avg_density('E4_1', 1, 141), 27.45)
            # reward_sequence.append( reward)
            # 性能指标参数
            for i in range(self.bottleneck_lane):
                self.state[i] = traci.lanearea.getLastStepOccupancy(self.detector_lane[i])
            for i in range(self.bottleneck_lane, self.bottleneck_lane + self.ramp_lane):
                self.state[i] = traci.lanearea.getLastStepOccupancy(self.ramp_detector[i - self.bottleneck_lane])
            for i in range(self.bottleneck_lane + self.ramp_lane,
                           self.bottleneck_lane + self.ramp_lane + self.down_stream_lane):
                self.state[i] = traci.lanearea.getLastStepOccupancy(
                    self.down_stream_detector[i - self.bottleneck_lane - self.ramp_lane])

            self.state[self.bottleneck_lane + self.ramp_lane + self.down_stream_lane] = get_bottleneck_speed('E4', 6,1, 141)
            self.TET += compute_TET('E4', 1, 141)
            self.TIT += compute_TIT('E4', 1, 141)
            bottleneck_avg_vehicle_TTC.append(get_average_ttc('E4', 1, 141))
            bottleneck_avg_density.append(get_bottleneck_avg_density('E4', 6,1, 141))
            bottleneck_avg_speed.append(get_bottleneck_speed('E4', 6,1, 141))

            fieldnames = [

                'Bottleneck Avg Density', 'Bottleneck Avg Speed', '瓶颈区域TTC',
                '瓶颈区车道1排队长度', '瓶颈区车道2排队长度',
                '限速值', '起点位置', '终点位置']

            if test:
                new_data = [
                    get_bottleneck_avg_density('E4', 6,1, 141), get_bottleneck_speed('E4', 6,1, 141),
                    get_average_ttc('E4',1, 141), traci.lanearea.getJamLengthMeters(self.detector_lane[0]),
                    traci.lanearea.getJamLengthMeters(self.detector_lane[1]),
                    self.speed_limit,
                    mapped_value, end_value]
                try:
                    with open(csv_file_path, mode='r') as file:
                        pass  # 如果文件存在，则不需要写入列名
                except FileNotFoundError:
                    with open(csv_file_path, mode='w', newline='') as file:
                        writer = csv.writer(file)
                        writer.writerow(fieldnames)

                # 打开 CSV 文件，选择追加模式
                with open(csv_file_path, mode='a', newline='') as file:
                    # 创建一个 CSV writer 对象
                    writer = csv.writer(file)
                    # 将新的数据写入 CSV 文件的新行
                    writer.writerow(new_data)
                print("新数据已添加到 CSV 文件中。")
            if test:
                self.total_row_num += 1
                self.ws.cell(row=self.total_row_num, column=2,
                             value=get_bottleneck_avg_density('E4', 6,1, 141))
                self.ws.cell(row=self.total_row_num, column=3,
                             value=get_bottleneck_speed('E4',6,1, 141))
                self.ws.cell(row=self.total_row_num, column=4,
                             value=get_average_ttc('E4',1, 141))
                self.ws.cell(row=self.total_row_num, column=5,
                             value=traci.lanearea.getJamLengthMeters(self.detector_lane[0]))
                self.ws.cell(row=self.total_row_num, column=6,
                             value=traci.lanearea.getJamLengthMeters(self.detector_lane[1]))
                self.ws.cell(row=self.total_row_num, column=7,
                             value=traci.lanearea.getJamLengthVehicle(self.detector_lane[0]))
                self.ws.cell(row=self.total_row_num, column=8,
                             value=traci.lanearea.getJamLengthVehicle(self.detector_lane[1]))
                self.ws.cell(row=self.total_row_num, column=9,
                             value=self.speed_limit)
                self.ws.cell(row=self.total_row_num, column=10,
                             value=mapped_value)
                self.ws.cell(row=self.total_row_num, column=11,
                             value=end_value)
                self.ws.cell(row=self.total_row_num, column=12,
                             value=self.TET)
                self.ws.cell(row=self.total_row_num, column=13,
                             value=self.TIT)

            self.step_num += 1

            jam_lengths = [
                traci.lanearea.getJamLengthMeters(self.detector_lane[i])
                for i in range(len(self.detector_lane))
            ]

            if any([
                jam_lengths[0] > 5,
                jam_lengths[1] > 0,

            ]):
                print("当前路段出现拥堵--------------")
                flag = 1
                mv.Exclusionjudgment(15)

                active_vehicle_ids = traci.vehicle.getIDList()

                if mv.cav_id:
                    for vehicle_id in mv.cav_id:
                        if vehicle_id in active_vehicle_ids:
                            vehicles.append(vehicle_id)
                            traci.vehicle.setSpeed(vehicle_id, self.speed_limit)
                            traci.vehicle.setLaneChangeMode(vehicle_id, 255)
                        else:
                            print(f"Vehicle {vehicle_id} is not currently on the road.")

                for veh_name in vehicles[:]:
                    try:
                        if end_value <= traci.vehicle.getLanePosition(veh_name):
                            traci.vehicle.setLaneChangeMode(veh_name, 1621)
                            traci.vehicle.setSpeed(veh_name, 120/3.6)
                            vehicles.remove(veh_name)
                    except traci.TraCIException:
                        vehicles.remove(veh_name)

            print(mv.controlled_position)
            for i in range(self.bottleneck_lane + self.ramp_lane + self.down_stream_lane + 1,
                           self.bottleneck_lane + self.ramp_lane + self.down_stream_lane + 1 + self.control_lane):
                self.state[i] = mv.controlled_position[
                    i - (self.bottleneck_lane + self.ramp_lane + self.down_stream_lane + 1)]

            state_sequence.append(self.state)

            # if traci.lanearea.getJamLengthMeters(self.detector_lane[0]) > 20 or \
            #         traci.lanearea.getJamLengthMeters(self.detector_lane[1]) > 10 or \
            #         traci.lanearea.getJamLengthMeters(self.detector_lane[2]) > 5 or \
            #         traci.lanearea.getJamLengthMeters(self.detector_lane[3]) > 0 or \
            #         traci.lanearea.getJamLengthMeters(self.detector_lane[4]) > 0 or \
            #         traci.lanearea.getJamLengthMeters(self.detector_lane[5]) > 0:
            #     print("当前路段出现拥堵--------------")
            #     flag = 1
            #     mv.Exclusionjudgment(15)
            #     active_vehicle_ids = traci.vehicle.getIDList()
            #     if mv.cav_id:
            #         for vehicle_id in mv.cav_id:
            #             if vehicle_id in active_vehicle_ids:
            #                 vehicles.append(vehicle_id)
            #                 traci.vehicle.setSpeed(vehicle_id, self.speed_limit)
            #                 traci.vehicle.setLaneChangeMode(vehicle_id, 255)
            #             else:
            #                 print(f"Vehicle {vehicle_id} is not currently on the road.")
            #     else:
            #         # 如果两辆车已经走到合流区 则重新在上游找
            #         for veh_name in vehicles[:]:
            #             try:
            #                 if end_value <= traci.vehicle.getLanePosition(veh_name):
            #                     traci.vehicle.setLaneChangeMode(veh_name, 1621)
            #                     traci.vehicle.setSpeed(veh_name, -1)
            #                     vehicles.remove(veh_name)
            #
            #             except traci.TraCIException:
            #                 vehicles.remove(veh_name)
            #     print(mv.controlled_position)
            #     for i in range(self.bottleneck_lane + self.ramp_lane + self.down_stream_lane + 1,
            #                    self.bottleneck_lane + self.ramp_lane + self.down_stream_lane + 1 + self.control_lane):
            #         self.state[i] = mv.controlled_position[
            #             i - (self.bottleneck_lane + self.ramp_lane + self.down_stream_lane + 1)]
            #     reward_safety = np.sum(np.array(bottleneck_avg_vehicle_TTC)) / 3.0
            #     reward_effiency = np.sum(np.array(bottleneck_avg_speed)) / (120 / 3.6)
            #     # print("当前交通效率奖励值", reward_effiency)
            #     # reward = reward_effiency * self.w1 + (1 - self.w1) * reward_safety
            #     # print(get_bottleneck_avg_density('E4', 6,1, 141), self.density_cri)
            #     # reward = accu_density(get_bottleneck_avg_density('E4', 6,1, 141) , self.density_cri)
            #     # print(get_bottleneck_lane_avg_density('E4_0', 1, 141), 25.81)
            #     # print(get_bottleneck_lane_avg_density('E4_1', 1, 141), 27.45)
            #     # print(get_bottleneck_avg_density('E4', 6, 1, 141), self.density_cri)
            #     # reward = accu_density(get_bottleneck_lane_avg_density('E4_0', 1, 141), 25.81) + accu_density(
            #     #     get_bottleneck_lane_avg_density('E4_1', 1, 141), 27.45)
            #     state_sequence.append(self.state)
            #
            #     # reward_sequence.append(flag * reward)
            #     reward_effiency_sequence.append(flag * reward_effiency)
            #     reward_safety_sequence.append(flag * reward_safety)
            # else:
            #     flag=0
            #     print(mv.controlled_position)
            #     for i in range(self.bottleneck_lane + self.ramp_lane + self.down_stream_lane + 1,
            #                    self.bottleneck_lane + self.ramp_lane + self.down_stream_lane + 1 + self.control_lane):
            #         self.state[i] =mv.controlled_position[
            #             i - (self.bottleneck_lane + self.ramp_lane + self.down_stream_lane + 1)]
            #     reward_safety = np.sum(np.array(bottleneck_avg_vehicle_TTC)) / 3.0
            #     reward_effiency = np.sum(np.array(bottleneck_avg_speed)) / (120 / 3.6)
            #     state_sequence.append(self.state)
            #     # print("当前交通效率奖励值", reward_effiency)
            #     # reward = reward_effiency * self.w1 + (1 - self.w1) * reward_safety
            #
            #     reward_effiency_sequence.append(flag * reward_effiency)
            #     reward_safety_sequence.append(flag * reward_safety)
            #     continue

        if test:
            if file1 == 'DDPG':
                self.wb.save('DDPG_output.xlsx')
            elif file1 == 'TD3':
                self.wb.save('TD3_output.xlsx')
            elif file1 == 'PPO':
                self.wb.save('PPO_output.xlsx')
            else:
                self.wb.save('output.xlsx')

        info = {}




        aggregation_time = self.aggregation_time  # 自己的 aggregation_time

        # 使用 np.array 来方便地进行逐元素相加
        sum_states = np.sum(state_sequence, axis=0)  # 按列相加
        averaged_states = sum_states / aggregation_time  # 每个元素除以 aggregation_time

        # 转换回列表（如果需要）
        averaged_states_list = averaged_states.tolist()

        # Calculate reward value as a sum of the sequence (assuming reward_sequence is defined)
        reward_value_array = np.sum(np.array(reward_sequence))

        # Print the results
        print("Transformed next state features:", averaged_states_list)
        print("Reward value as NumPy array:", reward_value_array)

        # Return relevant outputs as needed
        # return next_state_features_list, reward_value_array

        return averaged_states_list, reward_value_array,done, info



    def render(self):
        pass

    def reset(self, *args, **kwargs):
        self.mean_speeds = []
        state_sequence = [[0] * self.observation_dim for _ in range(self.aggregation_time)]
        self.TET = 0
        self.TIT = 0
        self.state = np.zeros(self.observation_dim)
        # self.state[-1] = np.array([0, 0, 0, 0])[:self.bottleneck_lane]
        self.speed_limit = 0
        self.Depart_end = 10
        self.step_num = 1
        self.sim_length = self.simulation_time / self.aggregation_time
        #######控制每次控制限速为300s  限速控制为300s此300s为同一个限速值。如果出现拥堵按照这个限速值。
        # writenewtrips([8000,9000,10000,9000,9000,8000], 154.24640151702852,[4500,5000,5500,6000,5500,5000], 182.98711898460425, 6, 0.6)
        # writenewtrips(main_mean_flow=4292.571, main_std_dev=154.24640151702852, ramp_mean_flow=2446.429,ramp_std_dev=182.98711898460425, hours=1, cav=0.6)
        # writenewtrips(main_mean_flow=8000, main_std_dev=154.24640151702852, ramp_mean_flow=4500,
        #               ramp_std_dev=182.98711898460425, 6, cav=0.6)
        # writenewtrips(main_mean_flow=8000, main_std_dev=154.24640151702852, ramp_mean_flow=4500,
        #               ramp_std_dev=182.98711898460425, hours=1, cav=0.6)
        writenewtrips([4000,5000,5500,5000,4500,4000], 154.24640151702852,[2450,2500,2750,3000,2500,2000], 182.98711898460425, 6, 0.6)

        traci.start(sumoCmd)
        return  self.state

    @classmethod
    def seed(cls, random_seed):
        pass

    def close(self):
        traci.close(False)
