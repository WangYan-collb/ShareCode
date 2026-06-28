import pandas as pd
import matplotlib.pyplot as plt

# 读取 CSV 文件
data = pd.read_csv(r'C:\Users\wangyan\Desktop\VSL_SUMO\TD3\TD3_logs\SUMO_ENV\TD3_SUMO_ENV_log_0.csv')

# 假设 CSV 文件中有三列，分别是 episode、timestep 和 reward 数据
x = data['episode']
y1 = data['timestep']
y2 = data['reward']

# 对曲线进行平滑处理
window_size = 5# 滑动窗口大小
y1_smooth = y1.rolling(window=window_size).mean()
y2_smooth = y2.rolling(window=window_size).mean()

# 创建一个包含两个子图的画布
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

# 绘制第一个子图
ax1.plot(x, y1_smooth, color='blue', label='Y1 (Smoothed)')
ax1.set_xlabel('Episode')
ax1.set_ylabel('Timestep')
ax1.set_title('Plot for Timestep (Smoothed)')
ax1.grid(True)
ax1.legend()

# 绘制第二个子图
ax2.plot(x, y2_smooth, color='red', label='Y2 (Smoothed)')
ax2.set_xlabel('Episode')
ax2.set_ylabel('Average Reward')
ax2.set_title('Plot for Average Reward (Smoothed)')
ax2.grid(True)
ax2.legend()

# 调整子图之间的间距
plt.tight_layout()

# 显示图形
plt.show()
