import numpy as np


def accu_speed_reward(normolized_speed):
    Rspeed = 80 / 3.6  # m/s
    Radd = 1.33
    if normolized_speed < Rspeed:
        reward = normolized_speed
    else:
        reward = normolized_speed * Radd
    return reward


def accu_all_reward(state, speed, cvs, density_cri):
    w1 = 0.8
    w2 = 0.2
    R = 1.5
    if density_cri >= state >= density_cri - 0.010:
        reward = (w1 * speed - w2 * cvs) * R
    else:
        reward = w1 * speed - w2 * cvs

    return reward


def accu_density(density, density_cri):
    # 定义奖励
    if density == density_cri:
        return 1.0
    elif density > density_cri:
        return 0.0
    else:
        # 使用 sigmoid 函数确保奖励在0到1之间
        # 这里的0.1是一个调节因子，可以根据需要进行调整
        reward = 1 / (1 + np.exp(-0.1 * (density_cri - density)))
        return reward


