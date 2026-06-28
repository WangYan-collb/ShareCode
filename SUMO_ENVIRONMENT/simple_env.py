import csv
import random
import string
from math import sqrt

import gym
from gym import Env, spaces
from gym.spaces import Box, MultiDiscrete, Discrete
import numpy as np
import traci
from numpy import float32

from simulation_utilities.road import *
from simulation_utilities.setup import *

import csv
import traci.constants as tc

import re

def writenewtrips(  main_flow, v_ratio):
    main_f = []
    # 输入数据




    # 按照比例分配流量
    for flow in main_flow:
        distribution = [int(flow * ratio) for ratio in v_ratio]
        main_f.append(distribution)

    # 打印结果
    print(main_f)
    # 计算 total_flow 和 cav_flow
    total_flow = [mf / 0.4 for mf in main_flow]
    cav_flow = [tf * 0.6 for tf in total_flow]

    # 打印结果
    print("Total Flow:", total_flow)
    print("CAV Flow:", cav_flow)
    with open(r'C:\Users\wangy\Desktop\Lane_Drop_china_mobile\configuration\warmup_congestion.xml',
              'w') as routes:
        routes.write("""<routes>""" + '\n')
        routes.write('\n')
        routes.write(
            # lcStrategic 战略性换道意愿
            # lcCooperative合作式换道意愿
            # lckeepright 遵循靠右行驶义务的意愿程度
            # lcOvertakeRight 违反不得在右侧超车规则的概率
            # lcLookaheadLeft该参数用于调整车辆在需要向左变道时的战略性前瞻距离与需要向右变道时的前瞻距离之间的比率。
            # lcSpeedGainLookahead
            # lcassertive较低的值表示车辆更愿意接受较小的前后间隔，并因此更倾向于选择目标车道。相反，较高的值表示车辆更愿意等待更大的前后间隔，因此更不容易变道到目标车道上。

            # lcMaxDistLatStandin较大的值会允许车辆在静止状态下进行更大范围的横向移动，而较小的值则限制了这种行为。
            # 黄车
            """<vType id="HDV_0" color="127,255,0" length="3.5" lcStrategic="-1"  speedFactor="normc(1,0.1,0.2,2)" carFollowModel="Krauss"  accel="2.6" decel="4.5" sigma="0.5" minGap="2" tau="1" />""" + '\n')
        routes.write(
            # 品红车
            """<vType id="HDV_1" color="255,0,255" length="3.5"   lcStrategic="0"    speedFactor="normc(1,0.1,0.2,2)"  carFollowModel="W99" accel="2.6" decel="4.5" cc1="1.5" tau="2" minGap="2" />""" + '\n')
        routes.write(
            # 红色车
            """<vType id="CAV" color="255,0,0" length="3.5"  lcStrategic="0"    carFollowModel="IDM" accel="3" decel="5.5" tau="0.3" minGap="1.4" />""" + '\n')
        routes.write(
            # 蓝色车
            """<vType id="HDV_2" color="30,144,255" length = "7.0"   lcStrategic="-1"    speedFactor="normc(1,0.1,0.2,2)" carFollowModel="W99" accel="1.5" decel="3.5" tau="1.5" minGap="3" />""" + '\n')
        routes.write('\n')
        # for i in range(len(edges)):
        #     routes.write("""  <route id=\"""" + str(i) + """\"""" + """ edges=\"""" + edges + """\"/> """ + '\n')
        routes.write(
            """<route id=\"""" + str('route0') + """\"""" + """ edges=\"""" + str("E1 E3 E2") + """\"/> """ + '\n')
        temp = 0
        step = 0

        for hours in range(len(main_f)):
            routes.write("""<flow id=\"""" + str('flow_{}_1'.format(hours)) + """\" vehsPerHour=\"""" + str(
                main_f[hours][0]) + """\" type=\"""" + str('HDV_1') + """\" begin=\"""" + str(
                0 + 600 * hours) + """\" end=\"""" + str(
                600 + 600 * hours) + """\" departLane=\"""" 'random' + """\"  departSpeed=\""""'speedLimit' + """\" departPos=\""""'base'"""\">""" + '\n')
            routes.write("""<route edges =\"""" + str("E1 E3 E2") + """\"/>""" + '\n')
            routes.write("""</flow>""")
            routes.write('\n')

            routes.write("""<flow id=\"""" + str('flow_{}_2'.format(hours)) + """\" vehsPerHour=\"""" + str(
                main_f[hours][1]) + """\" type=\"""" + str('HDV_2') + """\" begin=\"""" + str(
                0 + 600 * hours) + """\" end=\"""" + str(
                600 + 600 * hours) + """\" departLane=\"""" 'random' + """\"  departSpeed=\""""'speedLimit' + """\" departPos=\""""'base'"""\">""" + '\n')
            routes.write("""<route edges =\"""" + str("E1 E3 E2") + """\"/>""" + '\n')
            routes.write("""</flow>""")
            routes.write('\n')

            routes.write("""<flow id=\"""" + str('flow_{}_3'.format(hours)) + """\" vehsPerHour=\"""" + str(
                main_f[hours][2]) + """\" type=\"""" + str(
                'HDV_2') + """\" begin=\"""" + str(0 + 600 * hours) + """\" end=\"""" + str(
                600 + 600 * hours) + """\" departLane=\"""" 'random' + """\"  departSpeed=\""""'speedLimit' + """\" departPos=\""""'base'"""\">""" + '\n')

            routes.write("""<route edges =\"""" + str("E1 E3 E2") + """\"/>""" + '\n')
            routes.write("""</flow>""")
            routes.write('\n')

            m_in = np.random.poisson(lam=int(cav_flow[hours]))

            vNum = m_in
            dtime = np.random.uniform(0 + 600 * hours, 600 + 600 * hours, size=(int(vNum),))
            dtime.sort()
            cav_counter = 0  # 记录生成的CAV车辆数量

            for veh in range(int(vNum)):
                step += 1
                vType = 'CAV'
                # 生成CAV车辆ID
                vehicle_id = 'CAV.{}'.format(step)

                cav_counter += 1

                route = 'route0'
                routes.write("""<vehicle id=\"""" + str(vehicle_id) + """\" depart=\"""" + str(
                    round(dtime[veh], 1)) + """\" type=\"""" + str(
                    vType) + """\" departLane=\""""'random' + """\" departPos=\""""'base' + """\" departSpeed=\""""'speedLimit'"""\">""" + '\n')

                routes.write("""<route edges =\"""" + str("E1 E3 E2") + """\"/>""" + '\n')
                routes.write("""</vehicle>""")
                routes.write('\n')
            temp += vNum

        routes.write("""</routes>""")



def map_value(x, x_min=0, x_max=1, y_min=500, y_max=1000):
    """
    将输入范围的值映射到目标范围。

    参数:
    x (float): 输入范围中的值（0到1之间）。
    x_min (float): 输入范围的最小值（默认值为0）。
    x_max (float): 输入范围的最大值（默认值为1）。
    y_min (float): 目标范围的最小值（默认值为500）。
    y_max (float): 目标范围的最大值（默认值为1000）。

    返回:
    float: 映射到目标范围的值。
    """
    return y_min + (y_max - y_min) * (x - x_min) / (x_max - x_min)


def check_id_format(id_string):
    # 定义匹配规则，以CAV开头，后跟1个或多个数字
    pattern = r'^CAV\.\d+$'

    # 使用正则表达式匹配输入的ID
    if re.match(pattern, id_string):
        return True
    else:
        return False




def get_bottleneck_emossionCO():
    return traci.edge.getCOEmission('E3')


def get_downstream_emossionCO():
    return traci.edge.getCOEmission('E2')


def get_bottleneck_emossionCO2():
    return traci.edge.getCO2Emission('E3')


def get_downstream_emossionCO2():
    return traci.edge.getCO2Emission('E2')


def get_bottleneck_avg_speed():
    All_Vehicles = traci.vehicle.getIDList()
    speed = 0
    count = 0
    for cnt_Veh in range(len(All_Vehicles)):
        lane_id = traci.vehicle.getLaneID(All_Vehicles[cnt_Veh])
        lane_pos = traci.vehicle.getLanePosition(All_Vehicles[cnt_Veh])
        if (lane_id == 'E3_0' or lane_id == 'E3_1') and 499 >= lane_pos >= 1:
            speed += float(traci.vehicle.getSpeed(All_Vehicles[cnt_Veh]))
            count += 1
    if count == 0:
        speed = 0
        print("当前瓶颈区域没有车辆")
    else:
        speed /= count
        print("当前瓶颈区域的平均速度为{}m/s".format(speed))
    return speed


def generate_random_string(length):
    global generated_strings

    # 生成包含大小写字母和数字的字符集
    characters = string.ascii_letters + string.digits

    while True:
        # 通过随机选择字符生成字符串
        random_string = ''.join(random.choice(characters) for _ in range(length))

        # 检查新生成的字符串是否已经存在，如果不存在则返回该字符串
        if random_string not in generated_strings:
            generated_strings.add(random_string)
            return random_string


def get_bottleneck_travel_time():
    return traci.edge.getTraveltime('E3')


def get_downstream_travel_time():
    return traci.edge.getTraveltime('E2')


def get_bottleneck_fuel_consumption():
    return traci.edge.getFuelConsumption('E3')


def get_downstream_fuel_consumption():
    return traci.edge.getFuelConsumption('E2')


def get_travel_downstream_vehicle(lane_detector):
    count1 = np.zeros(len(lane_detector))
    # count2 = np.zeros(len(downlane_detector))

    for i in range(len(lane_detector)):
        count1[i] = traci.inductionloop.getLastStepVehicleNumber(lane_detector[i])
    # for i in range(len(downlane_detector)):
    #     count2[i] = traci.inductionloop.getLastStepVehicleNumber(uplane_detector[i])
    count = abs(np.sum(count1))
    print("上一时刻瓶颈区下游通过的车辆数============", count)
    return count


def get_bottleneck_avg_density():
    All_Vehicles = traci.vehicle.getIDList()
    density_num = 0
    for cnt_Veh in range(len(All_Vehicles)):
        veh_position = float(traci.vehicle.getLanePosition(All_Vehicles[cnt_Veh]))
        veh_linklane = traci.vehicle.getLaneID(All_Vehicles[cnt_Veh])
        if (veh_linklane == 'E3_0' or veh_linklane == 'E3_1') and (499 >= veh_position >= 1):
            density_num += 1

    density_num /= 1000  # veh/m/lane
    print("当前拥堵区域的平均密度为=================", density_num)
    return density_num


def compute_TIT(edge_id):
    TIT = 0
    TTCpie = 3  # 这里取的是3s
    vehicles_on_edge = traci.edge.getLastStepVehicleIDs(edge_id)

    for vehicle in vehicles_on_edge:
        # Check if TET is less than 3
        ttc = calculate_ttc(vehicle)
        if ttc < TTCpie:
            # Increment count and add TET to sum
            TIT += (1 / ttc - 1 / TTCpie)
    return TIT


def compute_TET(edge_id):
    deltaT = 1
    TTCpie = 3  # 这里取的是3s
    vehicles_on_edge = traci.edge.getLastStepVehicleIDs(edge_id)

    # Initialize variables for sum and count of eligible vehicles
    ttc_sum = 0


    vehicle_count = 0
    for vehicle in vehicles_on_edge:
        # Check if TET is less than 3
        ttc = calculate_ttc(vehicle)
        if ttc < TTCpie:
            # Increment count and add TET to sum
            vehicle_count += 1
    TET = vehicle_count * deltaT
    return TET


def get_average_ttc(edge_id):
    # Get vehicles on the specified edge
    vehicles_on_edge = traci.edge.getLastStepVehicleIDs(edge_id)

    # Initialize variables for sum and count of eligible vehicles
    ttc_sum = 0
    count = 0

    # Iterate over vehicles on the edge
    for vehicle_id in vehicles_on_edge:
        # Calculate TET for the vehicle
        ttc = calculate_ttc(vehicle_id)

        # Check if TET is less than 3
        if ttc < 3:
            # Increment count and add TET to sum
            count += 1
            ttc_sum += ttc

    # Calculate average TET
    average_ttc = ttc_sum / count if count > 0 else 0

    return average_ttc




def calculate_ttc(vehicle_id):
    """
    Calculate Time To Collision (TET) for a specific vehicle.
    """
    leading_vehicle_id_tuple = traci.vehicle.getLeader(vehicle_id)
    if leading_vehicle_id_tuple is None:  # No leading vehicle
        return float('inf')
    else:
        leading_vehicle_speed = traci.vehicle.getSpeed(leading_vehicle_id_tuple[0])
        current_vehicle_speed = traci.vehicle.getSpeed(vehicle_id)
        # Check if current vehicle speed is less than leading vehicle speed
        if current_vehicle_speed > leading_vehicle_speed:

            # Get length of leading vehicle\
            leading_vehicle_position = traci.vehicle.getPosition(leading_vehicle_id_tuple[0])
            current_vehicle_position = traci.vehicle.getPosition(vehicle_id)
            leading_vehicle_distance = abs(current_vehicle_position[0] - leading_vehicle_position[0])
            leading_vehicle_length = traci.vehicle.getLength(leading_vehicle_id_tuple[0])
            # Calculate TET by adding leading vehicle length to distance
            ttc = (leading_vehicle_distance + leading_vehicle_length) / (current_vehicle_speed - leading_vehicle_speed)
            return ttc
        else:
            return float('inf')



def get_cvs(segments):
    # monitor the safety of road segments (CVS) - stores cvs value for each segment for each aggregation time step
    cvs_sum = 0
    for lane in segments:
        # for cvs
        ids = traci.lane.getLastStepVehicleIDs(lane)
        speeds = []
        for id in ids:
            speeds.append(traci.vehicle.getSpeed(id))
        speeds = np.array(speeds)
        lane_avg = np.nanmean(speeds)
        lane_stdv = np.std(speeds)
        cvs_sum += lane_stdv / lane_avg
    cvs_seg = cvs_sum / len(segments)
    if np.isnan(cvs_seg):
        cvs_seg = 0
    print("======cvs======", cvs_seg)
    return cvs_seg


class SumoEnv(Env):
    def __init__(self):
        import openpyxl

        # 创建一个新的 Excel 工作簿
        self.wb = openpyxl.Workbook()
        # 激活工作表
        self.ws = self.wb.active
        # 设置表头
        self.ws['A1'] = 'Bottleneck Avg Density'
        self.ws['B1'] = 'Bottleneck Avg Speed'
        self.ws['C1'] = '下游区域单步通过车辆数'
        self.ws['D1'] = '车道1限速值'
        self.ws['E1'] = '车道2限速值'
        self.ws['F1'] = 'Bottleneck TET'
        self.ws['G1'] = '瓶颈区域1车道排队长度'
        self.ws['H1'] = '瓶颈区域2车道排队长度'
        self.ws['I1'] = '控制区域起点'
        self.ws['J1'] = '控制区域重点'

        self.total_row_num = 1
        self.TET = 0
        self.TIT = 0
        self.step_num = 1
        self.pre_step_speed = 108

        continuous_space0 = Box(low=0, high=1, dtype=np.float32)
        continuous_space1 = Box(low=0, high=1, dtype=np.float32)
        continuous_space2 = Box(low=0, high=1, dtype=np.float32)

        self.observation_space = spaces.Tuple(
            (continuous_space0, continuous_space1, continuous_space2))

        # 定义连续动作的范围
        self.continuous_action_space0 = spaces.Box(low=0, high=1.0, dtype=np.float32)
        self.continuous_action_space1 = spaces.Box(low=0, high=1.0, dtype=np.float32)
        self.continuous_action_space2 = spaces.Box(low=0, high=1.0, dtype=np.float32)
        self.continuous_action_space3 = spaces.Box(low=0, high=1.0, dtype=np.float32)
        self.action_space = spaces.Tuple((self.continuous_action_space0, self.continuous_action_space1,
                                          self.continuous_action_space2, self.continuous_action_space3))

        self.agent_num = 2
        self.action_dim = len(self.action_space.sample())
        self.observation_dim = len(self.observation_space.sample())
        self.bottleneck_lane = 2
        self.state = np.zeros(self.observation_dim)  # 三维 瓶颈区密度 刹车次数 是否拥堵
        self.simulation_time = 3000  # 仿真时长
        self.vmax = 70
        self.detector_lane = ['7', '8']
        # 设置仿真的长度
        self.aggregation_time = 30  # 1min
        self.sim_length = self.simulation_time / self.aggregation_time  # 240步
        self.pre_step_speed = [self.vmax for _ in range(self.agent_num)]
        self.agent_vsl = [0 for _ in range(self.agent_num)]
        self.mean_speeds = []
        self.flows = []
        self.cvs_seg_time = []
        self.emissions_over_time = []
        for i in range(len(all_segments)):
            self.cvs_seg_time.append([])
        # 限速值确定
        # self.minSpeed = 30  # km/h

        self.minSpeed = 10
        self.action_ecoffient =6
        self.k = (self.vmax - self.minSpeed) / self.action_ecoffient



    def step(self, action, last_action, file1, test):
        Agent_lane = ['E1_0', 'E1_1']
        bottleneck_lane = ['E3_0', 'E3_1']
        # 保存相关内容至excel表格中
        bottleneck_up_detector = ['e3_0_0', 'e3_1_0']

        downstream_up_detector = ['e2_0_0']
        bottleneck_avg_speed = []

        bottleneck_avg_density = []
        travel_downstream_vehicle = []
        bottleneck_avg_vehicle_TTC = []

        if self.sim_length <= 0:
            done = True
        else:
            done = False
        for i in range(self.agent_num):
            if last_action is None:
                self.pre_step_speed[i] = 80
        start_point = int(map_value(action[2], 0, 1, 500, 1000))
        end_point = int(map_value(action[2], 0, 1, 1500, 2000))
        for i in range(self.agent_num):
            self.agent_vsl[i] = np.floor(action[i] * self.action_ecoffient) * self.k + self.minSpeed

            self.pre_step_speed[i] = self.agent_vsl[i]

            self.agent_vsl[i] /= 3.6
            self.agent_vsl[i] = np.around(self.agent_vsl[i], 3)
            print("当前智能体的限速值", self.agent_vsl[i])

        print("上一步的限速为", self.pre_step_speed)

        self.sim_length -= 1

        for i in range(self.aggregation_time):
            traci.simulationStep()
            # 性能指标参数
            self.state[0] += get_bottleneck_avg_speed()  # 求瓶颈区平均速度
            for i in range(1, 1 + self.bottleneck_lane):
                self.state[i] += traci.lanearea.getLastStepOccupancy(self.detector_lane[i - 1])
                # 获取每个瓶颈区域车道的总密度

            bottleneck_avg_density.append(get_bottleneck_avg_density())

            bottleneck_avg_speed.append(get_bottleneck_avg_speed())

            travel_downstream_vehicle.append(
                get_travel_downstream_vehicle(downstream_up_detector))
            # bottleneck_avg_vehicle_TTC.append(compute_TTC())
            bottleneck_avg_vehicle_TTC.append(get_average_ttc('E3'))

            if test:
                self.total_row_num += 1
                self.ws.cell(row=self.total_row_num, column=1, value=get_bottleneck_avg_density())
                self.ws.cell(row=self.total_row_num, column=2, value=get_bottleneck_avg_speed())
                self.ws.cell(row=self.total_row_num, column=3,
                             value=get_travel_downstream_vehicle(downstream_up_detector
                                                                 ))
                self.ws.cell(row=self.total_row_num, column=4,
                             value=self.agent_vsl[0])
                self.ws.cell(row=self.total_row_num, column=5, value=self.agent_vsl[1])
                self.ws.cell(row=self.total_row_num, column=6, value=get_average_ttc('E3'))
                self.ws.cell(row=self.total_row_num, column=7,
                             value=traci.lanearea.getJamLengthMeters(self.detector_lane[0]))
                self.ws.cell(row=self.total_row_num, column=8,
                             value=traci.lanearea.getJamLengthMeters(self.detector_lane[1]))
                self.ws.cell(row=self.total_row_num, column=9, value=start_point)
                self.ws.cell(row=self.total_row_num, column=10, value=end_point)

            self.step_num += 1
            if traci.lanearea.getJamLengthMeters(self.detector_lane[0]) > 0 or traci.lanearea.getJamLengthMeters(
                    self.detector_lane[0]) > 5:
                print("道路出现拥堵----------")
                veh_ID = traci.vehicle.getIDList()
                for i in range(self.agent_num):
                    for ID in veh_ID:
                        if check_id_format(ID):
                            if end_point >= traci.vehicle.getLanePosition(ID) >= start_point:
                                if traci.vehicle.getLaneID(ID) == Agent_lane[i]:
                                    traci.vehicle.setSpeed(ID, self.agent_vsl[i])
            else:
                continue
            for i in range(self.agent_num):
                for ID in veh_ID:
                    if check_id_format(ID):
                        if traci.vehicle.getLanePosition(ID) >= end_point:
                            if traci.vehicle.getLaneID(ID) == Agent_lane[i]:
                                traci.vehicle.setSpeed(ID, -1)

        for i in range(self.observation_dim):
            self.state[i] /= self.aggregation_time
        # print("---------数据长度-----------", len(bottleneck_fuel_consumption))
        reward_safety = np.sum(np.array(bottleneck_avg_vehicle_TTC)) / self.aggregation_time / 3.0
        reward = reward_safety
        if test:
            if file1 == 'DDPG':
                self.wb.save('DDPG_output.xlsx')
            elif file1 == 'TD3':
                self.wb.save('TD3_output.xlsx')
            elif file1 == 'PPO_weight':
                self.wb.save('PPO_output.xlsx')
            else:
                self.wb.save('output.xlsx')
        info = {}
        return self.state, reward, done, info

    def render(self):
        pass

    def reset(self, *args, **kwargs):
        self.state = np.zeros(self.observation_dim)
        self.step_num = 1
        self.sim_length = self.simulation_time / self.aggregation_time
        self.pre_step_speed = [self.vmax for _ in range(self.agent_num)]
        self.agent_vsl = [0 for _ in range(self.agent_num)]

        main_flow = [100, 150, 200, 100, 50]
        veh_ratio = [0.4, 0.4, 0.2]
        writenewtrips(main_flow, veh_ratio)
        traci.start(sumoCmd)

        return self.state

    @classmethod
    def seed(cls, random_seed):
        pass

    def close(self):
        traci.close(False)
