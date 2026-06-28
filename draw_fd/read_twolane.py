import xml.etree.ElementTree as ET

def read_XML(file_path, parent_name, child_name, atr, edge_id):
    # 解析 XML 文件
    tree = ET.parse(file_path)
    root = tree.getroot()

    total_density = 0
    # 找到所有的 interval 元素
    intervals = root.findall(parent_name)

    # 遍历所有的 interval 元素
    for interval in intervals:
        # 找到 edge 元素
        edges = interval.findall(child_name)

        # 遍历所有的 edge 元素
        for edge in edges:
            # 如果 edge 的 id 是 "E4"
            if edge.get('id') == edge_id:
                # 遍历 edge 下的所有 lane 元素
                lanes = edge.findall('lane')
                for lane in lanes:
                    if lane.get('id') == 'E4_0' or lane.get('id') == 'E4_1':
                        # 获取 density 属性值
                        lane_density = lane.get(atr)
                        if lane_density is None:
                            lane_density = 0
                        else:
                            lane_density = float(lane_density)  # 确保转换为 float
                        total_density += lane_density

    return total_density

