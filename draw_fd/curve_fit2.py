import os
import numpy as np
import matplotlib.pyplot as plt
from draw_fd.read_lane import read_XML


def process_data(file_path):
    # 从 XML 文件中读取数据
    x_data = read_XML(file_path, ".//edge", ".//lane", "laneDensity", 'E4','E4_1')
    y_data = read_XML(file_path, ".//edge", ".//lane", "speed", 'E4','E4_1')

    x_data = np.array([float(x) for x in x_data])
    y_data = np.array([float(y) for y in y_data])

    # 计算 y_data
    y_data = np.array(y_data) * 3.6 * np.array(x_data)

    # 找到 y_data 的最大值
    max_y = np.max(y_data)

    # 找到 y_data 最大值的下标
    max_index = np.argmax(y_data)

    # 使用最大值的下标获取 x_data 中的对应值
    max_x = x_data[max_index]

    # 找到 y >= 1500 的 x 值
    selected_x_values = [x for x, y in zip(x_data, y_data) if y >= 1500]

    # 计算选取的点的 x 值平均值
    mean_x = np.mean(selected_x_values) if selected_x_values else None

    # 绘制图形
    plt.scatter(x_data, y_data, label='Data', color='blue', marker='o')
    plt.xlabel('density')  # 设置横坐标标签
    plt.ylabel('flow')  # 设置纵坐标标签
    plt.title('FD')  # 设置标题
    plt.legend()  # 显示图例
    plt.grid(True)  # 显示网格
    plt.show()

    return mean_x, max_y, max_x

file_path=r"C:\Users\wangy\Desktop\new_mvsl_pro\configuration\new_config\lane_out.xml"
mean_x, max_y, max_x = process_data(file_path)
print(f'平均 x 值: {mean_x}')
print(f'y 的最大值: {max_y}')
print(f'对应的 x 值: {max_x}')