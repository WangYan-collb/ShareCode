import re


def read_file_characterValue(file_path, target_attr, sort1, quchong):
    # 读取文件内容
    # 定义要查找的字符
    # 定义要查找的属性

    # 存储结果的集合（无重复值）
    values_set = set()
    values_list = []
    # 使用正则表达式匹配属性值
    with open(file_path, 'r') as file:
        for line in file:
            match = re.search(fr'{target_attr}="([^"]+)"', line)
            if match:
                # 获取匹配到的属性值
                value = float(match.group(1))
                if quchong:
                    # 将值添加到集合
                    values_set.add(value)
                else:
                    values_list.append(value)
    if quchong:
        if sort1:
            # 将集合转换为列表
            values_list = sorted(list(values_set))
        else:
            values_list = list(values_set)
    else:
        if sort1:
            # 将集合转换为列表
            values_list = sorted(list(values_list))
        else:
            values_list = list(values_list)
    # 打印结果
    # print(values_list)
    return values_list
# density = read_file_characterValue(file_path, 'density', False, False)
# speed = read_file_characterValue(file_path, 'speed', False, False)
# print(density)
# print(speed)