import xml.etree.ElementTree as ET



def read_XML(file_path,parent_name,child_name,atr,edges1,lane_id):
# 解析 XML 文件
    tree = ET.parse(file_path)
    root = tree.getroot()


    values_list = []
    # 找到所有的 edge 元素
    edges = root.findall(parent_name)

    # 遍历所有的 edge 元素
    for edge in edges:
        # 找到具有给定 lane id 的 edge 元素
        if edge.get('id') == edges1:
            # 找到所有的 lane 元素
            lanes = edge.findall(child_name)

            # 遍历所有的 lane 元素
            for lane in lanes:
                # 如果找到 lane id 为 "E0_0" 的 lane 元素，则输出其 lane_density 属性值
                # if lane.get('id') == 'e3_2':
                # if lane.get('id') == 'E4_0' or lane.get('id') == 'E4_1' or lane.get('id') == 'E4_2' or lane.get('id') == 'E4_3'or lane.get('id') == 'E4_4' or lane.get('id') == 'E4_5':
                if lane.get('id') == lane_id:
                    lane_density = lane.get(atr)
                    if lane_density==None:
                        lane_density=0
                    values_list.append(lane_density)

                    # print(f"Lane density of lane E0_0: {lane_density}")
    return values_list