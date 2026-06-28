import numpy as np


def writenewtrips(main_flow, v_ratio, r_flow):
    main_f = []
    # 输入数据
    ramp_flow = []
    # 按照比例分配流量
    for flow in main_flow:
        distribution = [int(flow * ratio) for ratio in v_ratio]
        main_f.append(distribution)

    for flow in r_flow:
        distribution = [int(flow * ratio) for ratio in v_ratio]
        ramp_flow.append(distribution)

    # 打印结果
    print(main_f)
    print(ramp_flow)
    # 计算 total_flow 和 cav_flow
    total_flow = [mf / 0.4 for mf in main_flow]
    cav_flow = [tf * 0.6 for tf in total_flow]

    # 打印结果
    print("Total Flow:", total_flow)
    print("CAV Flow:", cav_flow)
    with open(r'C:\Users\wangy\Desktop\united_env_merge\configuration\merge_veh.rou.xml',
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
            """<vType id="CAV" color="255,0,0" length="3.5"  lcStrategic="0"    carFollowModel="IDM" accel="3" decel="5.5" tau="1" minGap="1.4" />""" + '\n')
        routes.write(
            # 蓝色车
            """<vType id="HDV_2" color="30,144,255" length = "7.0"   lcStrategic="-1"    speedFactor="normc(1,0.1,0.2,2)" carFollowModel="W99" accel="1.5" decel="3.5" tau="1.5" minGap="3" />""" + '\n')
        routes.write('\n')
        # for i in range(len(edges)):
        #     routes.write("""  <route id=\"""" + str(i) + """\"""" + """ edges=\"""" + edges + """\"/> """ + '\n')
        routes.write(
            """<route id=\"""" + str('route0') + """\"""" + """ edges=\"""" + str("e1 e3 e4") + """\"/> """ + '\n')
        temp = 0
        step = 0

        for hours in range(len(main_f)):
            routes.write("""<flow id=\"""" + str('flow_{}_1'.format(hours)) + """\" vehsPerHour=\"""" + str(
                main_f[hours][0]) + """\" type=\"""" + str('HDV_0') + """\" begin=\"""" + str(
                0 + 600 * hours) + """\" end=\"""" + str(
                600 + 600 * hours) + """\" departLane=\"""" 'random' + """\"  departSpeed=\""""'speedLimit' + """\" departPos=\""""'base'"""\">""" + '\n')
            routes.write("""<route edges =\"""" + str("e1 e3 e4") + """\"/>""" + '\n')
            routes.write("""</flow>""")
            routes.write('\n')

            routes.write("""<flow id=\"""" + str('flow_{}_1_1'.format(hours)) + """\" vehsPerHour=\"""" + str(
                ramp_flow[hours][0]) + """\" type=\"""" + str('HDV_0') + """\" begin=\"""" + str(
                0 + 600 * hours) + """\" end=\"""" + str(
                600 + 600 * hours) + """\" departLane=\"""" 'random' + """\"  departSpeed=\""""'speedLimit' + """\" departPos=\""""'free'"""\">""" + '\n')
            routes.write("""<route edges =\"""" + str("e2 e4") + """\"/>""" + '\n')
            routes.write("""</flow>""")
            routes.write('\n')

            routes.write("""<flow id=\"""" + str('flow_{}_2'.format(hours)) + """\" vehsPerHour=\"""" + str(
                main_f[hours][1]) + """\" type=\"""" + str('HDV_1') + """\" begin=\"""" + str(
                0 + 600 * hours) + """\" end=\"""" + str(
                600 + 600 * hours) + """\" departLane=\"""" 'random' + """\"  departSpeed=\""""'speedLimit' + """\" departPos=\""""'base'"""\">""" + '\n')
            routes.write("""<route edges =\"""" + str("e1 e3 e4") + """\"/>""" + '\n')
            routes.write("""</flow>""")
            routes.write('\n')

            routes.write("""<flow id=\"""" + str('flow_{}_2_1'.format(hours)) + """\" vehsPerHour=\"""" + str(
                ramp_flow[hours][1]) + """\" type=\"""" + str('HDV_1') + """\" begin=\"""" + str(
                0 + 600 * hours) + """\" end=\"""" + str(
                600 + 600 * hours) + """\" departLane=\"""" 'random' + """\"  departSpeed=\""""'speedLimit' + """\" departPos=\""""'free'"""\">""" + '\n')
            routes.write("""<route edges =\"""" + str("e2 e4") + """\"/>""" + '\n')
            routes.write("""</flow>""")
            routes.write('\n')

            routes.write("""<flow id=\"""" + str('flow_{}_3'.format(hours)) + """\" vehsPerHour=\"""" + str(
                main_f[hours][2]) + """\" type=\"""" + str(
                'HDV_2') + """\" begin=\"""" + str(0 + 600 * hours) + """\" end=\"""" + str(
                600 + 600 * hours) + """\" departLane=\"""" 'random' + """\"  departSpeed=\""""'speedLimit' + """\" departPos=\""""'base'"""\">""" + '\n')

            routes.write("""<route edges =\"""" + str("e1 e3 e4") + """\"/>""" + '\n')
            routes.write("""</flow>""")
            routes.write('\n')

            routes.write("""<flow id=\"""" + str('flow_{}_3_1'.format(hours)) + """\" vehsPerHour=\"""" + str(
                ramp_flow[hours][2]) + """\" type=\"""" + str('HDV_2') + """\" begin=\"""" + str(
                0 + 600 * hours) + """\" end=\"""" + str(
                600 + 600 * hours) + """\" departLane=\"""" 'random' + """\"  departSpeed=\""""'speedLimit' + """\" departPos=\""""'free'"""\">""" + '\n')
            routes.write("""<route edges =\"""" + str("e2 e4") + """\"/>""" + '\n')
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

                routes.write("""<route edges =\"""" + str("e1 e3 e4") + """\"/>""" + '\n')
                routes.write("""</vehicle>""")
                routes.write('\n')
            temp += vNum

        routes.write("""</routes>""")
