import pandas as pd
import matplotlib.pyplot as plt

# 读取 CSV 文件
data = pd.read_csv(r'C:\Users\wangyan\Desktop\VSL_SUMO\Ddpg\DDPG_logs\SUMO_ENV\DDPG_SUMO_ENV_log_3.csv')

# 假设 CSV 文件中有三列，分别是 x、y1 和 y2 数据
x = data['episode']
y1 = data['timestep']
y2 = data['reward']

# 创建一个包含两个子图的画布
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

# 绘制第一个子图
ax1.plot(x, y1, color='blue', label='Y1')
ax1.set_xlabel('X Label')
ax1.set_ylabel('Y1 Label')
ax1.set_title('Plot for Y1')
ax1.grid(True)
ax1.legend()

# 绘制第二个子图
ax2.plot(x, y2, color='red', label='Y2')
ax2.set_xlabel('X Label')
ax2.set_ylabel('Y2 Label')
ax2.set_title('Plot for Y2')
ax2.grid(True)
ax2.legend()

# 调整子图之间的间距
plt.tight_layout()

# 显示图形
plt.show()