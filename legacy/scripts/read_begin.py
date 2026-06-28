import os
import xml.etree.ElementTree as ET

from draw_fd.curve_fit import process_data

current_file_path = os.path.abspath(__file__)

# 获取项目根目录（假设 'ppo' 和 'configuration' 同属一个根目录）
project_root = os.path.dirname(current_file_path)  # 当前在 ppo 目录下



# 拼接文件路径
file_path = os.path.join(project_root, 'configuration', 'new_config','lane_out.xml')
# 拼接文件路径
filename1 = os.path.join(project_root, 'configuration', 'new_config','edge_out.xml')
print(file_path)
print(filename1)
# 定义要超过的密度阈值
mean_x, max_y, max_x = process_data(file_path)
print(f'平均 x 值: {mean_x}')
print(f'y 的最大值: {max_y}')
print(f'对应的 x 值: {max_x}')
density_threshold = max_x

tree = ET.parse(filename1)
root = tree.getroot()

first_begin = None
last_begin = None

# 遍历所有的interval元素
for interval in root.findall('interval'):
    begin = float(interval.get('begin'))

    # 查找其中的edge元素
    for edge in interval.findall('edge'):
        edge_id = edge.get('id')
        density_str = edge.get('density')

        # 检查edge ID是否为'E3'以及density属性是否存在
        if edge_id == 'E4' and density_str is not None:
            try:
                density = float(density_str)

                # 如果density超过指定值，更新first_begin和last_begin
                if density > density_threshold:
                    if first_begin is None:
                        first_begin = begin
                    last_begin = begin
                    break  # 只需要找到第一个和最后一个begin，找到符合条件的后可以跳出内层循环
            except ValueError:
                # 如果density无法转换为浮点数，跳过该元素
                print(f"Warning: invalid density value '{density_str}' at begin={begin}")

    # # 如果已经找到了最后一个符合条件的begin，则可以退出外层循环
    # if last_begin is not None and first_begin is not None:
    #     break

# 打印结果
if first_begin is not None:
    print(f'First begin: {first_begin}')
if last_begin is not None:
    print(f'Last begin: {last_begin}')