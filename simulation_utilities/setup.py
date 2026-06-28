import os
import sys
from get_configuration_path.get_path import *
# 设置SUMO_HOME环境变量
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("请设置环境变量 'SUMO_HOME'")

# 初始化Sumo仿真
executable = 'sumo-gui.exe' if os.name == 'nt' else 'sumo-gui'
executable1 = 'sumo.exe'
sumoBinary = os.path.join(os.environ['SUMO_HOME'], 'bin', executable1)


def build_sumo_cmd(config_file=filename):
    return [sumoBinary, "-c", str(config_file), '--start']


sumoCmd = build_sumo_cmd(filename)
