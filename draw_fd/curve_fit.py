import os
import numpy as np
import matplotlib.pyplot as plt
from draw_fd.read_xml import read_XML

# 全局字体与样式：Times New Roman；对可用的文本元素统一加粗
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.weight'] = 'normal'
plt.rcParams['axes.labelweight'] = 'normal'
plt.rcParams['axes.titleweight'] = 'normal'
plt.rcParams['pdf.fonttype'] = 42   # 矢量嵌入
plt.rcParams['ps.fonttype'] = 42    # 矢量嵌入

# 可选：设置图例默认字号（全局），如不设置则使用 legend(prop=...) 中的 fontsize
plt.rcParams['legend.fontsize'] = 8


def process_data(file_path: str):
    # 从 XML 读取数据
    x_data_raw = read_XML(file_path, ".//edge", ".//lane", "laneDensity", 'E4')
    y_data_raw = read_XML(file_path, ".//edge", ".//lane", "speed", 'E4')

    if not x_data_raw or not y_data_raw:
        raise ValueError("XML 中未读取到有效的 laneDensity 或 speed 数据。")

    x_data = np.array([float(x) for x in x_data_raw])
    y_data = np.array([float(y) for y in y_data_raw])

    # 计算流量：flow = speed * 3.6 * density
    flow = y_data * 3.6 * x_data

    # 最大流量及对应密度
    max_flow = np.max(flow)
    max_index = np.argmax(flow)
    max_density = x_data[max_index]

    # 选取流量 >= 1500 的密度并求平均
    selected_densities = x_data[flow >= 1500]
    mean_density = np.mean(selected_densities) if len(selected_densities) > 0 else None

    # 绘图
    fig, ax = plt.subplots(figsize=(3.25, 2.5))
    ax.scatter(x_data, flow, label='Data', color='blue', marker='o', s=12)

    ax.set_xlabel('Density (veh/km)', fontweight='normal')
    ax.set_ylabel('Flow (veh/h)', fontweight='normal')
    ax.set_title('Fundamental Diagram', fontweight='normal')
    ax.grid(True, linestyle='--', alpha=0.5)

    # 图例加粗（正确方式：通过 prop 设置 weight）
    ax.legend(prop={'family': 'Times New Roman', 'weight': 'normal'})

    # 可选：避免科学计数法
    ax.ticklabel_format(style='plain', axis='both', useOffset=False)
    ax.tick_params(axis='both', which='major', labelsize=8)

    plt.tight_layout()

    # 保存为矢量图（PDF 与 SVG）
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    out_dir = os.path.dirname(file_path)
    plt.savefig(os.path.join(out_dir, f"{base_name}_FD.pdf"),
                format='pdf', bbox_inches='tight', pad_inches=0.02)
    plt.savefig(os.path.join(out_dir, f"{base_name}_FD.svg"),
                format='svg', bbox_inches='tight', pad_inches=0.02)

    plt.show()

    return mean_density, max_flow, max_density


if __name__ == "__main__":
    file_path = r"C:\Users\wangy\Desktop\new_mvsl_pro\configuration\new_config\lane_out.xml"
    mean_x, max_y, max_x = process_data(file_path)
    print(f'平均 x 值: {mean_x}')
    print(f'y 的最大值: {max_y}')
    print(f'对应的 x 值: {max_x}')