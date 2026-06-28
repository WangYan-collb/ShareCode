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

from PPO.TransformerFeatureExtractor import TransformerFeatureExtractor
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

        self.vmax = 70
        self.minSpeed = 10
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
        self.max_output = 1800
        self.min_output = 1500
        self.max_end_output = 600
        self.min_end_output = 300

        self.detector_lane = ['13', '14', '15', '16', '17']
        self.ramp_detector = ['11', '12']
        self.down_stream_detector = ['19', '20', '21', '22']
        # self.upstream_detector = ['12', '13']
        self.mean_speeds = []
        self.flows = []
        self.cvs_seg_time = []
        self.emissions_over_time = []
        for i in range(len(all_segments)):
            self.cvs_seg_time.append([])

    def step(self,  test):
        flag = 0
        state_sequence = []
        action_sequence = []
        reward_sequence = []
        next_state_sequence = []
        reward_effiency_sequence = []
        reward_safety_sequence = []
        done_sequence=[]

        vehicles = []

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





        self.sim_length -= 1
        self.flag = False
        for i in range(self.aggregation_time):
            traci.simulationStep()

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
                self.total_row_num += 1
                self.ws.cell(row=self.total_row_num, column=2,
                             value=get_bottleneck_avg_density('E4', 6,1, 141))
                self.ws.cell(row=self.total_row_num, column=3,
                             value=get_bottleneck_speed('E4', 6,1, 141))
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



                self.ws.cell(row=self.total_row_num, column=12,
                             value=self.TET)
                self.ws.cell(row=self.total_row_num, column=13,
                             value=self.TIT)

            self.step_num += 1



            state_sequence.append(self.state)


        if test:

            self.wb.save('output.xlsx')

        info = {}



        return done, info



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
        writenewtrips([4000,5000,5500,5000,4500,4000], 154.24640151702852,[2450,2500,2750,3000,2500,2000], 182.98711898460425, 6, 0.6)
        # writenewtrips(main_mean_flow=4292.571, main_std_dev=154.24640151702852, ramp_mean_flow=2446.429,ramp_std_dev=182.98711898460425, hours=1, cav=0.6)
        # writenewtrips(main_mean_flow=4292.571, main_std_dev=154.24640151702852, ramp_mean_flow=4000,ramp_std_dev=182.98711898460425, hours=1, cav=0.6)

        # writenewtrips(main_mean_flow=8000, main_std_dev=154.24640151702852, ramp_mean_flow=4500,
        #               ramp_std_dev=182.98711898460425,  cav=0.6)
        traci.start(sumoCmd)
        return  self.state

    @classmethod
    def seed(cls, random_seed):
        pass

    def close(self):
        traci.close(False)



num_episode = 1
env = SumoEnv()
step = 0
for ep in range(1, num_episode + 1):
    state = env.reset()
    while step < env.simulation_time/env.aggregation_time:
        print("当前第{}步".format(step))
        env.step(True)
        step += 1
    step = 0
    env.close()