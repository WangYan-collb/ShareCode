import pandas as pd
import matplotlib.pyplot as plt

# 第一步：读取 CSV 文件并保存为 Excel 文件
csv_file = r'C:\Users\wangy\Desktop\new_mvsl_pro\TD3\TD3_logs\SUMO_ENVIRONMENT\TD3_SUMO_ENVIRONMENT_log_2.csv'
excel_file = r'C:\Users\wangy\Desktop\new_mvsl_pro\TD3\TD3_logs\SUMO_ENVIRONMENT\TD3_SUMO_ENVIRONMENT_log_2.xlsx'

# 读取 CSV 文件并保存为 Excel 文件
data = pd.read_csv(csv_file, encoding='utf-8')
data.to_excel(excel_file, index=False)  # 保存为 Excel 文件

# 第二步：读取 Excel 文件的第一列和第三列
excel_data = pd.read_excel(excel_file)
episode = excel_data.iloc[:, 0]  # 第 1 列
reward = excel_data.iloc[:, 2]   # 第 3 列

# 打印 'episode' 列确认
print(episode)

# 计算每10个数据的平均值
window_size = 10
reward_avg = reward.rolling(window=window_size).mean()

# 设置图形的大小
plt.figure(figsize=(12, 8))

# 绘制平均 reward 曲线
plt.plot(episode, reward_avg, label='Reward (avg)', color='b', linestyle='-')

# 添加图例
plt.legend()

# 设置坐标轴标签和标题
plt.xlabel('Episode')
plt.ylabel('Value')
plt.title('Average Reward Over Episodes')

# 显示网格
plt.grid(True)

# 显示图形
plt.show()
