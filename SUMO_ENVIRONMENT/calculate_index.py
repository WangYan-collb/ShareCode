# 全局变量，用于存储已经生成的字符串
import random
import re
import string

import traci

generated_strings = set()


def generate_random_string(length):
    global generated_strings

    # 生成包含大小写字母和数字的字符集
    characters = string.ascii_letters + string.digits

    while True:
        # 通过随机选择字符生成字符串
        random_string = 'CAV.' + ''.join(random.choice(characters) for _ in range(length))

        # 检查新生成的字符串是否已经存在，如果不存在则返回该字符串
        if random_string not in generated_strings:
            generated_strings.add(random_string)
            return random_string


def generate_unique_vehicle_id(existing_ids, length=3):
    while True:
        new_id = generate_random_string(length)
        if new_id not in existing_ids:
            return new_id


def assign_lane():
    lanes = ["e1_0", "e1_1"]
    first_lane = random.choice(lanes)
    second_lane = lanes[1] if first_lane == lanes[0] else lanes[0]
    return first_lane, second_lane


def check_id_format(id_string):
    # 定义匹配规则，以CAV开头，后跟1个或多个数字
    pattern = r'^CAV\.\d+$'

    # 使用正则表达式匹配输入的ID
    if re.match(pattern, id_string):
        return True
    else:
        return False


def is_position_safe(lane_id, pos):
    vehicles_in_lane = traci.lane.getLastStepVehicleIDs(lane_id)
    for vehicle_id in vehicles_in_lane:
        vehicle_pos = traci.vehicle.getPosition(vehicle_id)
        if abs(vehicle_pos[0] - pos) < 2:  # Check if the position is too close to any vehicle
            return False
    return True


def compute_TIT(edge_id,start_point,end_point):
    TIT = 0
    TTCpie = 3  # 这里取的是3s
    vehicles_on_edge = traci.edge.getLastStepVehicleIDs(edge_id)

    for vehicle in vehicles_on_edge:
        if end_point >= traci.vehicle.getLanePosition(vehicle) >= start_point:
        # Check if TET is less than 3
            ttc = calculate_ttc(vehicle)
            if ttc < TTCpie:
                # Increment count and add TET to sum
                TIT += (1 / ttc - 1 / TTCpie)
    return TIT


def compute_TET(edge_id,start_point,end_point):
    deltaT = 1
    TTCpie = 3  # 这里取的是3s
    vehicles_on_edge = traci.edge.getLastStepVehicleIDs(edge_id)

    # Initialize variables for sum and count of eligible vehicles
    ttc_sum = 0

    vehicle_count = 0
    for vehicle in vehicles_on_edge:
        if end_point >= traci.vehicle.getLanePosition(vehicle) >= start_point:
        # Check if TET is less than 3
            ttc = calculate_ttc(vehicle)
            if ttc < TTCpie:
                # Increment count and add TET to sum
                vehicle_count += 1
    TET = vehicle_count * deltaT
    return TET


def get_average_ttc(edge_id, start_point, end_point):
    # Get vehicles on the specified edge
    vehicles_on_edge = traci.edge.getLastStepVehicleIDs(edge_id)
    V_ehicles = []

    for vehicle_id in vehicles_on_edge:
        # print(traci.vehicle.getLanePosition(vehicle_id))
        if end_point >= traci.vehicle.getLanePosition(vehicle_id) >= start_point:
            V_ehicles.append(vehicle_id)

    # Initialize variables for sum and count of eligible vehicles
    ttc_sum = 0
    count = 0

    # Iterate over vehicles on the edge
    for vehicle_id in V_ehicles:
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
