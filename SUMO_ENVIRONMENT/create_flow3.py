
import numpy as np
from get_configuration_path.get_path import config_dir

def writenewtrips(main_mean_flow, main_std_dev, ramp_mean_flow, ramp_std_dev, ten_minitues,cav):
    def generate_flow(mean, std_dev):
        flow = int(np.random.normal(mean, std_dev))
        if flow < 0:
            raise ValueError("Generated flow is negative, regenerating...")
        return flow

    # 初始化主干道和匝道的流量
    main_f = []
    ramp_f = []

    # 按照正态分布生成每小时的流量
    for _ in range(ten_minitues):
        while True:
            try:
                main_flow = generate_flow(main_mean_flow[_], main_std_dev)
                ramp_flow = generate_flow(ramp_mean_flow[_], ramp_std_dev)
                break
            except ValueError as e:
                print(e)

        main_f.append(main_flow)
        ramp_f.append(ramp_flow)

    # Paper-style fleet composition:
    # passenger-car-type vehicles account for 80% of demand, truck-type HDV3
    # accounts for 20%, and the CAV penetration rate is applied inside the
    # passenger-car portion. Remaining passenger cars are split between HDV1
    # and HDV2.
    cav_ratio = cav
    passenger_ratio = 0.8
    truck_ratio = 0.2

    total_flow = []
    cav_flow = []
    hdv_flows = []
    ramp_hdv_flows = []

    for flow in main_f:
        cav_flow.append(int(flow * passenger_ratio * cav_ratio))
        hdv_passenger_flow = int(flow * passenger_ratio * (1 - cav_ratio))
        truck_flow = int(flow * truck_ratio)
        hdv_flows.append([int(hdv_passenger_flow * 0.5), int(hdv_passenger_flow * 0.5), truck_flow])
        total_flow.append(flow)

    for flow in ramp_f:
        ramp_hdv_passenger_flow = int(flow * passenger_ratio * (1 - cav_ratio))
        ramp_truck_flow = int(flow * truck_ratio)
        ramp_hdv_flows.append([int(ramp_hdv_passenger_flow * 0.5), int(ramp_hdv_passenger_flow * 0.5), ramp_truck_flow])

    # 打印结果
    print("Main Flow:", main_f)
    print("CAV Flow:", cav_flow)
    print("HDV Flows:", hdv_flows)
    print("Ramp Flow:", ramp_f)
    print("Ramp HDV Flows:", ramp_hdv_flows)
    print("Total Flow:", total_flow)

    route_file = config_dir / "new_config" / "merge_veh.rou.xml"
    route_file.parent.mkdir(parents=True, exist_ok=True)

    with route_file.open('w', encoding='utf-8') as routes:
        routes.write("""<routes>""" + '\n')
        routes.write('\n')
        routes.write(
            """<vType id="HDV_0" color="127,255,0" length="3.5" lcStrategic="-1"  speedFactor="normc(1,0.1,0.2,2)" carFollowModel="Krauss"  accel="2.6" decel="4.5" sigma="0.5" minGap="2" tau="1" />""" + '\n')
        routes.write(
            """<vType id="HDV_1" color="255,0,255" length="3.5"   lcStrategic="0"    speedFactor="normc(1,0.1,0.2,2)"  carFollowModel="W99" accel="2.6" decel="4.5" cc1="1.5" tau="2" minGap="2" />""" + '\n')
        routes.write(
            """<vType id="CAV" color="255,0,0" length="3.5"  lcStrategic="0"    carFollowModel="IDM" accel="3" decel="5.5" tau="1" minGap="1.4" />""" + '\n')
        routes.write(
            """<vType id="HDV_2" color="30,144,255" length = "7.0"   lcStrategic="-1"    speedFactor="normc(1,0.1,0.2,2)" carFollowModel="W99" accel="1.5" decel="3.5" tau="1.5" minGap="3" />""" + '\n')
        routes.write('\n')
        routes.write(
            """<route id=\"""" + str('route0') + """\"""" + """ edges=\"""" + str("E1 E4 E6") + """\"/> """ + '\n')

        step = 0

        for hour in range(ten_minitues):
            for i in range(3):
                routes.write("""<flow id=\"""" + str(f'flow_{hour}_{i+1}') + """\" vehsPerHour=\"""" + str(
                    hdv_flows[hour][i]) + """\" type=\"""" + str(f'HDV_{i}') + """\" begin=\"""" + str(
                    0 + 600 * hour) + """\" end=\"""" + str(
                    600 + 600 * hour) + """\" departLane=\"""" 'random' + """\"  departSpeed=\""""'speedLimit' + """\" departPos=\""""'base'"""\">""" + '\n')
                routes.write("""<route edges =\"""" + str("E1 E4  E6") + """\"/>""" + '\n')
                routes.write("""</flow>""")
                routes.write('\n')

                routes.write("""<flow id=\"""" + str(f'flow_{hour}_{i+1}_ramp') + """\" vehsPerHour=\"""" + str(
                    ramp_hdv_flows[hour][i]) + """\" type=\"""" + str(f'HDV_{i}') + """\" begin=\"""" + str(
                    0 + 600 * hour) + """\" end=\"""" + str(
                    600 + 600 * hour) + """\" departLane=\"""" 'random' + """\"  departSpeed=\""""'speedLimit' + """\" departPos=\""""'free'"""\">""" + '\n')
                routes.write("""<route edges =\"""" + str("E2 E3 E4  E6") + """\"/>""" + '\n')
                routes.write("""</flow>""")
                routes.write('\n')

            m_in = np.random.poisson(lam=cav_flow[hour])
            dtime = np.random.uniform(0 + 600 * hour, 600 + 600 * hour, size=(m_in,))
            dtime.sort()
            for veh in range(m_in):
                step += 1
                vehicle_id = f'CAV.{step}'
                routes.write("""<vehicle id=\"""" + str(vehicle_id) + """\" depart=\"""" + str(
                    round(dtime[veh], 1)) + """\" type=\"""" + str(
                    'CAV') + """\" departLane=\""""'random' + """\" departPos=\""""'base' + """\" departSpeed=\""""'speedLimit'"""\">""" + '\n')
                routes.write("""<route edges =\"""" + str("E1 E4  E6") + """\"/>""" + '\n')
                routes.write("""</vehicle>""")
                routes.write('\n')

        routes.write("""</routes>""")

# 示例调用
# writenewtrips(main_mean_flow=4292.571, main_std_dev= 154.24640151702852, ramp_mean_flow=2446.429, ramp_std_dev=182.98711898460425, hours=1,cav=0.8)


# 示例调用
