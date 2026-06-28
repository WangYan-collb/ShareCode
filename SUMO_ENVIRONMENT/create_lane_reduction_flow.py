import numpy as np

from get_configuration_path.get_path import lane_reduction_config_dir


def write_lane_reduction_trips(main_mean_flow, main_std_dev, ten_minutes, cav):
    """Write route demand for the paper Scenario 2 lane-reduction bottleneck.

    Scenario 2 has only a mainline stream: four lanes upstream, a temporary
    one-lane closure through the bottleneck, and four lanes downstream.
    """

    def generate_flow(mean, std_dev):
        flow = int(np.random.normal(mean, std_dev))
        if flow < 0:
            raise ValueError("Generated flow is negative, regenerating...")
        return flow

    main_f = []
    for index in range(ten_minutes):
        while True:
            try:
                main_f.append(generate_flow(main_mean_flow[index], main_std_dev))
                break
            except ValueError as exc:
                print(exc)

    passenger_ratio = 0.8
    truck_ratio = 0.2
    cav_ratio = cav

    cav_flow = []
    hdv_flows = []
    for flow in main_f:
        cav_flow.append(int(flow * passenger_ratio * cav_ratio))
        hdv_passenger_flow = int(flow * passenger_ratio * (1 - cav_ratio))
        truck_flow = int(flow * truck_ratio)
        hdv_flows.append([int(hdv_passenger_flow * 0.5), int(hdv_passenger_flow * 0.5), truck_flow])

    print("Lane-reduction Main Flow:", main_f)
    print("Lane-reduction CAV Flow:", cav_flow)
    print("Lane-reduction HDV Flows:", hdv_flows)

    route_file = lane_reduction_config_dir / "lane_reduction.rou.xml"
    route_file.parent.mkdir(parents=True, exist_ok=True)

    with route_file.open("w", encoding="utf-8") as routes:
        routes.write("<routes>\n\n")
        routes.write(
            '<vType id="HDV_0" color="127,255,0" length="3.5" lcStrategic="-1" '
            'speedFactor="normc(1,0.1,0.2,2)" carFollowModel="Krauss" '
            'accel="2.6" decel="4.5" sigma="0.5" minGap="2.5" tau="2.0" />\n'
        )
        routes.write(
            '<vType id="HDV_1" color="255,0,255" length="3.5" lcStrategic="0" '
            'speedFactor="normc(1,0.1,0.2,2)" carFollowModel="W99" '
            'accel="2.0" decel="5.0" cc1="1.5" tau="1.4" minGap="2.0" />\n'
        )
        routes.write(
            '<vType id="HDV_2" color="30,144,255" length="7.0" lcStrategic="-1" '
            'speedFactor="normc(1,0.1,0.2,2)" carFollowModel="W99" '
            'accel="1.5" decel="3.5" tau="1.5" minGap="3.0" />\n'
        )
        routes.write(
            '<vType id="CAV" color="255,0,0" length="3.5" lcStrategic="0" '
            'carFollowModel="IDM" accel="3.0" decel="5.5" tau="1.0" minGap="1.4" />\n\n'
        )
        routes.write('<route id="mainline" edges="E1 E4 E6"/>\n')

        step = 0
        for interval in range(ten_minutes):
            begin = 600 * interval
            end = 600 + 600 * interval
            for vehicle_type_index in range(3):
                routes.write(
                    f'<flow id="lane_reduction_hdv_{interval}_{vehicle_type_index}" '
                    f'vehsPerHour="{hdv_flows[interval][vehicle_type_index]}" '
                    f'type="HDV_{vehicle_type_index}" begin="{begin}" end="{end}" '
                    'departLane="random" departSpeed="speedLimit" departPos="base">\n'
                )
                routes.write('<route edges="E1 E4 E6"/>\n')
                routes.write("</flow>\n")

            cav_count = np.random.poisson(lam=cav_flow[interval])
            depart_times = np.random.uniform(begin, end, size=(cav_count,))
            depart_times.sort()
            for vehicle_index in range(cav_count):
                step += 1
                routes.write(
                    f'<vehicle id="CAV.{step}" depart="{round(float(depart_times[vehicle_index]), 1)}" '
                    'type="CAV" departLane="random" departPos="base" departSpeed="speedLimit">\n'
                )
                routes.write('<route edges="E1 E4 E6"/>\n')
                routes.write("</vehicle>\n")

        routes.write("</routes>\n")
