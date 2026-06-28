import random
import re
import string

import numpy as np
import traci


#####################################获取道路密度。
def get_bottleneck_avg_density(edge_id, lane_number, start_position, end_position):
    All_Vehicles = traci.vehicle.getIDList()
    lane = []
    for i in range(lane_number):
        lane.append('{}_{}'.format(edge_id, i))
    density_num = 0

    for cnt_Veh in range(len(All_Vehicles)):
        veh_position = float(traci.vehicle.getLanePosition(All_Vehicles[cnt_Veh]))
        veh_linklane = traci.vehicle.getLaneID(All_Vehicles[cnt_Veh])
        for id_lane in lane:
            if veh_linklane == id_lane and (end_position >= veh_position >= start_position):
                density_num += 1
    if start_position >= end_position:
        print("位置选择出现错误")
    density_num /= (end_position - start_position)  # veh/km/lane
    density_num /= lane_number
    density_num *= 1000
    print("当前拥堵区域的平均密度为=================", density_num)
    return density_num


def get_bottleneck_lane_avg_density(lane_id, start_point, end_point):
    All_Vehicles = traci.vehicle.getIDList()
    density_num = 0
    for cnt_Veh in range(len(All_Vehicles)):
        veh_position = float(traci.vehicle.getLanePosition(All_Vehicles[cnt_Veh]))
        veh_linklane = traci.vehicle.getLaneID(All_Vehicles[cnt_Veh])
        if veh_linklane == lane_id and (end_point >= veh_position >= start_point):
            density_num += 1
    if start_point >= end_point:
        print("位置选择出现错误")
    density_num /= (end_point - start_point)  # veh/m
    density_num *=1000
    print("当前控制区域1的平均密度为=================", density_num)
    return density_num

#################################获取污染物排放量++=================================

def get_bottleneck_emossionCO():
    return traci.edge.getCOEmission('e3')


def get_downstream_emossionCO():
    return traci.edge.getCOEmission('e4')


def get_bottleneck_emossionCO2():
    return traci.edge.getCO2Emission('e3')


def get_downstream_emossionCO2():
    return traci.edge.getCO2Emission('e4')





def get_bottleneck_speed(edge_id, lanenumber, start_point, end_point):
    All_Vehicles = traci.vehicle.getIDList()
    lane = []
    for i in range(lanenumber):
        lane.append('{}_{}'.format(edge_id, i))

    speed = 0
    count = 0
    for cnt_Veh in range(len(All_Vehicles)):
        lane_id = traci.vehicle.getLaneID(All_Vehicles[cnt_Veh])
        lane_pos = traci.vehicle.getLanePosition(All_Vehicles[cnt_Veh])
        for id_lane in lane:
            if lane_id == id_lane and end_point >= lane_pos >= start_point:
                speed += float(traci.vehicle.getSpeed(All_Vehicles[cnt_Veh]))
                count += 1
    if count == 0:
        speed = 0
    else:
        speed /= count
    return speed

def get_network_avg_speed():
    All_Vehicles = traci.vehicle.getIDList()
    speed = 0
    for cnt_Veh in range(len(All_Vehicles)):
        speed += float(traci.vehicle.getSpeed(All_Vehicles[cnt_Veh]))
    if len(All_Vehicles) == 0:
        speed = 0
        print("当前路网中没有车辆")
    else:
        speed /= len(All_Vehicles)
        print("当前整个路网的平均速度为{}m/s".format(speed))
    return speed




def get_bottleneck_travel_time():
    return traci.edge.getTraveltime('e3')


def get_downstream_travel_time():
    return traci.edge.getTraveltime('e4')


def get_bottleneck_fuel_consumption():
    return traci.edge.getFuelConsumption('e3')


def get_downstream_fuel_consumption():
    return traci.edge.getFuelConsumption('e4')


def get_travel_vehicle_id(uplane_detector):
    vehnicle_id_list = []
    for i in range(len(uplane_detector)):
        vehnicle_id_list.append(traci.inductionloop.getLastStepVehicleIDs(uplane_detector[i]))
    if len(vehnicle_id_list) == 0:
        print("上一时刻瓶颈区下游没有通过的车辆============")
    return vehnicle_id_list










