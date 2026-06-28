import pandas as pd
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display

# 读取 CSV 文件
data = pd.read_csv(
    r'C:\Users\wangy\Desktop\new_mvsl_pro\PPO\PPO_logs\SUMO_ENVIRONMENT_NEW\PPO_SUMO_ENVIRONMENT_NEW_log_182.csv')

# 假设 CSV 文件中有 'episode' 和 'reward' 列
episode = data['episode']
reward = data['reward']


# 创建一个绘制函数
def plot_smooth(window_size):
    plt.figure(figsize=(12, 8))

    # 计算滑动窗口平均值
    reward_avg = reward.rolling(window=window_size).mean()

    # 绘制曲线
    plt.plot(episode, reward_avg, label=f'Reward (avg, window={window_size})', color='b', linestyle='-')

    # 添加图例、标签和标题
    plt.legend()
    plt.xlabel('Episode')
    plt.ylabel('Value')
    plt.title(f'Average Reward Over Episodes with Smoothing Window Size {window_size}')

    # 显示网格
    plt.grid(True)

    # 显示图形
    plt.show()


# 创建滑动条
window_slider = widgets.IntSlider(value=1, min=1, max=50, step=1, description='Window Size:', continuous_update=False)

# 使用滑动条动态更新图形
output = widgets.interactive_output(plot_smooth, {'window_size': window_slider})

# 显示滑动条和图形
display(window_slider, output)
