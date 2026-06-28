import xml.etree.ElementTree as ET

def read_XML(file_path, interval_name, edge_name, atr, edges1):
    # 解析 XML 文件
    tree = ET.parse(file_path)
    root = tree.getroot()

    values_list = []
    # 找到所有的 interval 元素
    intervals = root.findall(interval_name)

    # 遍历所有的 interval 元素
    for interval in intervals:
        # 在每个 interval 中找到所有的 edge 元素
        edges = interval.findall(edge_name)

        # 遍历所有的 edge 元素
        for edge in edges:
            # 找到具有给定 id 的 edge 元素
            if edge.get('id') == edges1:
                # 提取 laneDensity 属性的值
                lane_density = edge.get(atr)
                if lane_density is None:
                    lane_density = 0  # 如果属性不存在，则设为0
                values_list.append(lane_density)

    return values_list


