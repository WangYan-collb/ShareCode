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
from SUMO_ENVIRONMENT.control_utils import CongestionDetector, map_mvsl_action
# from draw_fd.curve_fit import process_data
from simulation_utilities.road import *
from simulation_utilities.setup import *
from SUMO_ENVIRONMENT.calculate_index import *
from SUMO_ENVIRONMENT.create_lane_reduction_flow import write_lane_reduction_trips
from SUMO_ENVIRONMENT.create_flow3 import *
from SUMO_ENVIRONMENT.get_flowinfo import *


class SumoEnv(Env):

    def __init__(self):
        self.wb = None
        self.ws = None
        self.verbose = False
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
        self.bottleneck_lane = 6  # 或者6
        self.ramp_lane = 2
        self.down_stream_lane = 5
        self.formation_feature_dim = 8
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
        # Formation feedback features:
        # speed limit, target gap, control start, control end, active flag,
        # CAV coverage, fallback flag, selected CAV count ratio.
        for _ in range(self.formation_feature_dim):
            continuous_obs_spaces.append(Box(low=0, high=1, dtype=np.float32))

        # 定义 observation_space
        self.observation_space = spaces.Tuple(tuple(continuous_obs_spaces))

        # Four continuous MVSL actions:
        # speed limit, longitudinal search gap, control-zone start, control-zone end.
        self.action_space = spaces.Tuple(
            tuple(spaces.Box(low=0, high=1.0, dtype=np.float32) for _ in range(4)))

        self.action_dim = len(self.action_space.sample())
        self.observation_dim = len(self.observation_space.sample())
        self._log(self.observation_dim)
        self.state = np.zeros(self.observation_dim)  # 三维 瓶颈区密度 刹车次数 是否拥堵
        self.formation_feature_start = self.observation_dim - self.formation_feature_dim

        self.vmax = 110
        self.minSpeed = 60
        self.action_ecoffient = 10
        self.k = (self.vmax - self.minSpeed) / self.action_ecoffient
        self.speed_limit = 0  # 120km/h    自由流速度
        self.last_reference_speed_mps = 30.0
        self.congestion_detector = CongestionDetector(
            density_threshold=self.density_cri,
            release_density=max(self.density_cri - 3, 1),
            queue_threshold_m=5.0,
            low_speed_threshold_mps=15.0,
            persistence_steps=2,
        )
        self.controlled_vehicles = set()
        self.last_formation_feedback = {
            "control_active": 0.0,
            "coverage_ratio": 0.0,
            "fallback_used": 0.0,
            "selected_cav_count_ratio": 0.0,
            "speed_limit_ratio": 0.0,
            "target_gap_ratio": 0.0,
            "control_start_ratio": 0.0,
            "control_end_ratio": 0.0,
        }
        self.last_reward_components = {}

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
        self.randomize_training_demand = True
        self.test_cav_penetration = 0.3
        self.test_main_flow = None
        self.test_ramp_flow = None
        self.fixed_target_gap_m = None
        self.scenario_name = "m25_on_ramp"
        self.disable_mvsl_control = False
        self.cav_penetration_range = (0.1, 0.8)
        self.main_flow_base = np.array([4000, 5000, 5500, 5000, 4500, 4000], dtype=float)
        self.ramp_flow_base = np.array([2450, 2500, 2750, 3000, 2500, 2000], dtype=float)
        self._configure_scenario_runtime()
        for i in range(len(all_segments)):
            self.cvs_seg_time.append([])

    def _log(self, *args):
        if self.verbose:
            print(*args)

    def _configure_scenario_runtime(self):
        if self.scenario_name == "lane_reduction":
            self.detector_lane = ['13', '14', '15']
            self.ramp_detector = []
            self.down_stream_detector = ['19', '20', '21', '22']
            self.bottleneck_edge = 'E4'
            self.bottleneck_metric_lanes = 3
            self.bottleneck_start_position = 1
            self.bottleneck_end_position = 296
            self.controlled_edge = 'E1'
            self.sumo_config_file = lane_reduction_filename
        else:
            self.detector_lane = ['13', '14', '15', '16', '17']
            self.ramp_detector = ['11']
            self.down_stream_detector = ['19', '20', '21', '22']
            self.bottleneck_edge = 'E4'
            self.bottleneck_metric_lanes = 6
            self.bottleneck_start_position = 1
            self.bottleneck_end_position = 141
            self.controlled_edge = 'E1'
            self.sumo_config_file = filename

    def _safe_detector_occupancy(self, detectors, index):
        if index >= len(detectors):
            return 0.0
        try:
            return traci.lanearea.getLastStepOccupancy(detectors[index])
        except traci.TraCIException:
            return 0.0

    def _compute_step_reward(
        self,
        density,
        speed_mps,
        average_ttc,
        tit,
        tet,
        control_active,
        formation_feedback,
    ):
        density_error = abs(float(density) - self.density_cri) / max(float(self.density_cri), 1.0)
        density_reward = 1.0 - float(np.clip(density_error, 0.0, 1.5)) / 1.5

        free_flow_speed_mps = self.vmax / 3.6
        speed_reward = float(np.clip(speed_mps / max(free_flow_speed_mps, 1.0), 0.0, 1.0))

        ttc_penalty = 0.0
        if average_ttc > 0:
            ttc_penalty = float(np.clip((3.0 - average_ttc) / 3.0, 0.0, 1.0))
        exposure_penalty = float(np.clip((tit + tet) / 10.0, 0.0, 1.0))
        safety_penalty = 0.5 * ttc_penalty + 0.5 * exposure_penalty

        formation_reward = 0.0
        control_cost = 0.0
        if control_active:
            formation_reward = 0.10 * formation_feedback["coverage_ratio"]
            if formation_feedback["fallback_used"]:
                formation_reward -= 0.05
            control_cost = 0.03 * float(
                np.clip((self.vmax - self.speed_limit) / max(self.vmax - self.minSpeed, 1), 0.0, 1.0)
            )

        reward = 0.45 * density_reward + 0.35 * speed_reward - 0.15 * safety_penalty
        reward += formation_reward - control_cost

        self.last_reward_components = {
            "density_reward": density_reward,
            "speed_reward": speed_reward,
            "safety_penalty": safety_penalty,
            "formation_reward": formation_reward,
            "control_cost": control_cost,
            "reward": reward,
        }
        return reward

    def _write_formation_feedback(self, mvsl_action, mv, control_active):
        coverage_ratio = float(np.clip(mv.coverage_ratio, 0.0, 1.0))
        selected_count_ratio = float(np.clip(len(mv.cav_id) / max(float(mv.lane_number), 1.0), 0.0, 1.0))
        feedback = {
            "speed_limit_ratio": float(np.clip(mvsl_action.speed_limit_kmh / max(self.vmax, 1), 0.0, 1.0)),
            "target_gap_ratio": float(np.clip(mvsl_action.target_gap_m / 100.0, 0.0, 1.0)),
            "control_start_ratio": float(np.clip(mvsl_action.control_start_m / max(self.max_output, 1), 0.0, 1.0)),
            "control_end_ratio": float(np.clip(mvsl_action.control_end_m / max(self.max_output, 1), 0.0, 1.0)),
            "control_active": 1.0 if control_active else 0.0,
            "coverage_ratio": coverage_ratio,
            "fallback_used": 1.0 if mv.fallback_used else 0.0,
            "selected_cav_count_ratio": selected_count_ratio,
        }
        self.last_formation_feedback = feedback
        values = [
            feedback["speed_limit_ratio"],
            feedback["target_gap_ratio"],
            feedback["control_start_ratio"],
            feedback["control_end_ratio"],
            feedback["control_active"],
            feedback["coverage_ratio"],
            feedback["fallback_used"],
            feedback["selected_cav_count_ratio"],
        ]
        self.state[self.formation_feature_start:self.formation_feature_start + self.formation_feature_dim] = values
        return feedback

    def step(self, action,  file1, test):
        flag = 0
        state_sequence = []
        action_sequence = []
        reward_sequence = []
        next_state_sequence = []
        reward_effiency_sequence = []
        reward_safety_sequence = []
        done_sequence=[]

        vehicles = list(self.controlled_vehicles)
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


        self._configure_scenario_runtime()
        mvsl_action = map_mvsl_action(action, reference_speed_mps=self.last_reference_speed_mps)
        if self.fixed_target_gap_m is not None:
            mvsl_action.target_gap_m = float(self.fixed_target_gap_m)
        self.speed_limit = mvsl_action.speed_limit_kmh
        speed_new = self.speed_limit / 3.6  # 转换为m/s
        speed_new = np.around(speed_new, 3)

        mapped_value = mvsl_action.control_start_m
        end_value = mvsl_action.control_end_m
        self._log(mapped_value, end_value)
        self._log("==============准备的车辆限速值===========", speed_new, "目标搜索间隙:", mvsl_action.target_gap_m)

        mv = moving_bottleneck()
        mv.start_position = mapped_value
        self._log("位置", mv.start_position)
        mv.end_position = end_value
        mv.lane_number = self.control_lane
        mv.controlled_edge = self.controlled_edge
        mv.get_controlledarea_info()
        # print(mv.controlled_laneid)

        self.sim_length -= 1
        self.flag = False
        for i in range(self.aggregation_time):
            traci.simulationStep()

            # print(get_bottleneck_lane_avg_density('E4_0', 1, 141), 25.81)
            # print(get_bottleneck_lane_avg_density('E4_1', 1, 141), 27.45)
            # # print(get_bottleneck_avg_density('E4', 6, 1, 141), self.density_cri)
            # reward = accu_density(get_bottleneck_lane_avg_density('E4_0', 1, 141), 25.81) + accu_density(
            #     get_bottleneck_lane_avg_density('E4_1', 1, 141), 27.45)
            # reward_sequence.append( reward)
            # 性能指标参数
            for state_index in range(self.bottleneck_lane - 1):
                self.state[state_index] = self._safe_detector_occupancy(self.detector_lane, state_index)
            ramp_offset = self.bottleneck_lane - 1
            for state_index in range(self.ramp_lane - 1):
                self.state[ramp_offset + state_index] = self._safe_detector_occupancy(
                    self.ramp_detector, state_index
                )
            downstream_offset = ramp_offset + self.ramp_lane - 1
            for state_index in range(self.down_stream_lane):
                self.state[downstream_offset + state_index] = self._safe_detector_occupancy(
                    self.down_stream_detector, state_index
                )

            self.state[self.bottleneck_lane + self.ramp_lane + self.down_stream_lane] = get_bottleneck_speed(
                self.bottleneck_edge,
                self.bottleneck_metric_lanes,
                self.bottleneck_start_position,
                self.bottleneck_end_position,
            )
            current_tet = compute_TET(self.bottleneck_edge, self.bottleneck_start_position, self.bottleneck_end_position)
            current_tit = compute_TIT(self.bottleneck_edge, self.bottleneck_start_position, self.bottleneck_end_position)
            self.TET += current_tet
            self.TIT += current_tit
            current_average_ttc = get_average_ttc(
                self.bottleneck_edge, self.bottleneck_start_position, self.bottleneck_end_position
            )
            bottleneck_avg_vehicle_TTC.append(current_average_ttc)
            current_density = get_bottleneck_avg_density(
                self.bottleneck_edge,
                self.bottleneck_metric_lanes,
                self.bottleneck_start_position,
                self.bottleneck_end_position,
            )
            current_speed = get_bottleneck_speed(
                self.bottleneck_edge,
                self.bottleneck_metric_lanes,
                self.bottleneck_start_position,
                self.bottleneck_end_position,
            )
            self.last_reference_speed_mps = max(float(current_speed), 1.0)
            bottleneck_avg_density.append(current_density)
            bottleneck_avg_speed.append(current_speed)

            fieldnames = [

                'Bottleneck Avg Density', 'Bottleneck Avg Speed', '瓶颈区域TTC',
                '瓶颈区车道1排队长度', '瓶颈区车道2排队长度',
                '限速值', '起点位置', '终点位置']

            if test and self.ws is not None:
                new_data = [
                    current_density, current_speed,
                    current_average_ttc,
                    traci.lanearea.getJamLengthMeters(self.detector_lane[0]),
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
                self._log("新数据已添加到 CSV 文件中。")
            if test and self.ws is not None:
                self.total_row_num += 1
                self.ws.cell(row=self.total_row_num, column=2,
                             value=current_density)
                self.ws.cell(row=self.total_row_num, column=3,
                             value=current_speed)
                self.ws.cell(row=self.total_row_num, column=4,
                             value=current_average_ttc)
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
                traci.lanearea.getJamLengthMeters(detector_id)
                for detector_id in self.detector_lane
            ]

            control_active = self.congestion_detector.update(
                density=current_density,
                speed_mps=current_speed,
                queue_length_m=max(jam_lengths) if jam_lengths else 0,
                tit=current_tit,
                tet=current_tet,
            )
            if self.disable_mvsl_control:
                control_active = False

            if control_active:
                self._log("当前路段出现拥堵--------------")
                flag = 1
                mv.Exclusionjudgment(mvsl_action.target_gap_m)

                active_vehicle_ids = traci.vehicle.getIDList()

                if mv.cav_id:
                    for vehicle_id in mv.cav_id:
                        if vehicle_id in active_vehicle_ids:
                            vehicles.append(vehicle_id)
                            self.controlled_vehicles.add(vehicle_id)
                            traci.vehicle.setSpeed(vehicle_id, speed_new)
                            traci.vehicle.setLaneChangeMode(vehicle_id, 255)
                        else:
                            self._log(f"Vehicle {vehicle_id} is not currently on the road.")

                for veh_name in vehicles[:]:
                    try:
                        if end_value <= traci.vehicle.getLanePosition(veh_name):
                            traci.vehicle.setLaneChangeMode(veh_name, 1621)
                            traci.vehicle.setSpeed(veh_name, 120/3.6)
                            vehicles.remove(veh_name)
                            self.controlled_vehicles.discard(veh_name)
                    except traci.TraCIException:
                        vehicles.remove(veh_name)
                        self.controlled_vehicles.discard(veh_name)

            formation_feedback = self._write_formation_feedback(mvsl_action, mv, control_active)
            step_reward = self._compute_step_reward(
                density=current_density,
                speed_mps=current_speed,
                average_ttc=current_average_ttc,
                tit=current_tit,
                tet=current_tet,
                control_active=control_active,
                formation_feedback=formation_feedback,
            )
            reward_sequence.append(step_reward)

            self._log(mv.controlled_position)
            for i in range(self.bottleneck_lane + self.ramp_lane + self.down_stream_lane + 1,
                           self.bottleneck_lane + self.ramp_lane + self.down_stream_lane + 1 + self.control_lane):
                self.state[i] = mv.controlled_position[
                    i - (self.bottleneck_lane + self.ramp_lane + self.down_stream_lane + 1)]

            state_sequence.append(self.state.copy())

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

        if test and self.wb is not None:
            if file1 == 'DDPG':
                self.wb.save('DDPG_output.xlsx')
            elif file1 == 'TD3':
                self.wb.save('TD3_output.xlsx')
            elif file1 == 'PPO':
                self.wb.save('PPO_output.xlsx')
            else:
                self.wb.save('output.xlsx')

        info = {
            "control_active": bool(flag),
            "coverage_ratio": mv.coverage_ratio,
            "fallback_used": mv.fallback_used,
            "selected_cav_count": len(mv.cav_id),
            "speed_limit_kmh": self.speed_limit,
            "target_gap_m": mvsl_action.target_gap_m,
            "control_start_m": mapped_value,
            "control_end_m": end_value,
            "formation_feedback": self.last_formation_feedback,
            "reward_components": self.last_reward_components,
        }

        reward_value_array = np.sum(np.array(reward_sequence))
        return state_sequence, reward_value_array, done, info



    def render(self):
        pass

    def reset(self, *args, **kwargs):
        self._configure_scenario_runtime()
        self.mean_speeds = []
        state_sequence = [[0] * self.observation_dim for _ in range(self.aggregation_time)]
        self.TET = 0
        self.TIT = 0
        self.state = np.zeros(self.observation_dim)
        # self.state[-1] = np.array([0, 0, 0, 0])[:self.bottleneck_lane]
        self.speed_limit = 0
        self.last_reference_speed_mps = 30.0
        self.congestion_detector.reset()
        self.controlled_vehicles.clear()
        self.last_formation_feedback = {
            "control_active": 0.0,
            "coverage_ratio": 0.0,
            "fallback_used": 0.0,
            "selected_cav_count_ratio": 0.0,
            "speed_limit_ratio": 0.0,
            "target_gap_ratio": 0.0,
            "control_start_ratio": 0.0,
            "control_end_ratio": 0.0,
        }
        self.last_reward_components = {}
        self.state[self.formation_feature_start:self.formation_feature_start + self.formation_feature_dim] = 0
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
        if self.scenario_name == "lane_reduction":
            active_main_flow_base = np.array([4293, 4293, 4293, 4293, 4293, 4293], dtype=float)
            active_ramp_flow_base = np.zeros(6, dtype=float)
        else:
            active_main_flow_base = self.main_flow_base
            active_ramp_flow_base = self.ramp_flow_base

        if self.randomize_training_demand:
            cav_penetration = float(np.random.uniform(*self.cav_penetration_range))
            main_scale = float(np.random.uniform(0.85, 1.15))
            ramp_scale = float(np.random.uniform(0.85, 1.20))
            main_flow = np.maximum(active_main_flow_base * main_scale, 1).astype(int).tolist()
            ramp_flow = np.maximum(active_ramp_flow_base * ramp_scale, 0).astype(int).tolist()
        else:
            cav_penetration = float(self.test_cav_penetration)
            main_flow = list(self.test_main_flow) if self.test_main_flow is not None else active_main_flow_base.astype(int).tolist()
            ramp_flow = list(self.test_ramp_flow) if self.test_ramp_flow is not None else active_ramp_flow_base.astype(int).tolist()

        if self.scenario_name == "lane_reduction":
            write_lane_reduction_trips(main_flow, 154.24640151702852, 6, cav_penetration)
        else:
            writenewtrips(main_flow, 154.24640151702852, ramp_flow, 182.98711898460425, 6, cav_penetration)

        traci.start(build_sumo_cmd(self.sumo_config_file))
        return  state_sequence

    @classmethod
    def seed(cls, random_seed):
        random.seed(random_seed)
        np.random.seed(random_seed)
        return [random_seed]

    def close(self):
        traci.close(False)
