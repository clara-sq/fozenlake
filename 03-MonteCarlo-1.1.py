#优化： greedy + 平均滑动+ 增大训练次数 + 绘制图像 -> 72% 77% 37% 43% 不稳定

from FrozenLake import FrozenLake, print_policy, test_game
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

#策略选择函数
#"""使用 ε-greedy 策略选择动作"""
def select_action(state, Q, epsilon): #使用ε,11%
    if np.random.random() < epsilon:
        return np.random.randint(len(Q[state]))
    else:
        return np.argmax(Q[state])

#执行游戏并记录整条路径
def play_game(env, Q,epsilon=0.1, max_steps=200):
    state = env.reset()
    episode = []
    finished = False
    step = 0

    while not finished:
        # action = select_action(state, Q, mode="both")
        action = select_action(state, Q, epsilon) #使用ε-greedy策略选择动作
        next_state, reward, finished = env.step(action)
        experience = (state, action, finished, reward)
        episode.append(experience)
        if step >= max_steps:
            break
        state = next_state
        step += 1

    return np.array(episode, dtype=object)


# 计算滑动平均
def moving_average(data, window_size=5):
    return np.convolve(data, np.ones(window_size) / window_size, mode='valid')


#蒙特卡罗强化学习
def monte_carlo(env, episodes=10000, test_policy_freq=1000):
    nS, nA = 16, 4
    Q = np.zeros((nS, nA), dtype=np.float64)
    returns = { }
    success_rate = []  # 记录成功率

    for i in range(episodes):
        # 线性递减 epsilon
        # epsilon = max(0.05, 1 - i / episodes)       #稳定，11%
        epsilon = max(0.05, 1 - 0.95 * i / episodes)   #不稳定，43%

        # 玩一局游戏
        episode = play_game(env, Q, epsilon)
        visited = np.zeros((nS, nA), dtype=bool)

        for t, (state, action, _, _) in enumerate(episode):
            state_action = (state, action)
            if not visited[state][action]:
                visited[state][action] = True
                discount = np.array([0.9 ** i for i in range(len(episode[t:]))])
                reward = episode[t:, -1]
                G = np.sum(discount * reward)
                if returns.get(state_action):
                    returns[state_action].append(G)
                else:
                    returns[state_action] = [G]

                # Q[state][action] = sum(returns[state_action]) / len(returns[state_action])
                # Q[state][action] = Q[state][action] + 1/len(returns[state_action]) * (G - Q[state][action])
                Q[state][action] = np.mean(returns[(state, action)])

        if i % test_policy_freq == 0:
            pi = lambda s: np.argmax(Q[s])
            success = test_game(env, pi)
            success_rate.append(success)
            print("Test episode {} Reaches goal {:.2f}%.".format(i, success * 100))

    # 训练完毕后，提取最终策略
    # final_policy = lambda s: {s: a for s, a in enumerate(np.argmax(Q, axis=1))}[s]
    final_policy = lambda s: np.argmax(Q[s])
    return final_policy, Q, success_rate



if __name__ == '__main__':
    env = FrozenLake()
    policy_mc, Q , success_rate = monte_carlo(env, episodes=50000)   #加大训练回合
    print_policy(policy_mc)
    print('Reaches goal {:.2f}%. '.format(test_game(env, policy_mc) * 100))

    # 成功率折线图
    x = np.arange(0, len(success_rate)) * 1000  # 每1000回合测试一次

    plt.figure(figsize=(10, 5))
    plt.plot(x, success_rate, label='Success Rate', alpha=0.5)

    ma = moving_average(success_rate, 5)
    plt.plot(x[len(x) - len(ma):], ma, label='Moving Average', linewidth=3)

    plt.xlabel('Training Episodes')
    plt.ylabel('Success Rate')
    plt.title('Policy Performance During Training')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()






#
# #优化： softmax策略 + 平均滑动+ 增大训练次数 + 绘制图像 ->  66% 77% 69% 75% 稳定
# # 优化： UCB策略 + 平均滑动+ 增大训练次数 + 绘制图像 ->  74%  63% 67% 68%  稳定
# from FrozenLake import FrozenLake, print_policy, test_game
# import numpy as np
# import matplotlib
# matplotlib.use('TkAgg')
# import matplotlib.pyplot as plt
#
# # 策略选择函数
# # 新增：Softmax策略函数
# def select_action_softmax(state, Q, temperature):
#     """使用 Softmax 策略选择动作"""
#     q_values = Q[state]
#     # 防止数值溢出，减去最大值
#     q_values = q_values - np.max(q_values)
#     exp_q = np.exp(q_values / temperature)
#     probs = exp_q / np.sum(exp_q)
#     action = np.random.choice(len(q_values), p=probs)
#     return action
# # 新增：UCB 策略函数
# # def select_action_ucb(state, Q, N, t, c=1.0):
# #     """使用 UCB 策略选择动作"""
# #     q_values = Q[state]
# #     n_values = N[state]
# #
# #     ucb_values = np.zeros_like(q_values)
# #
# #     for a in range(len(q_values)):
# #         if n_values[a] == 0:
# #             # 从未选过的动作优先，UCB值设为正无穷
# #             ucb_values[a] = np.inf
# #         else:
# #             # UCB公式
# #             ucb_values[a] = q_values[a] + c * np.sqrt(np.log(t + 1) / n_values[a])  # t+1防止log(0)
# #
# #     action = np.argmax(ucb_values)
# #     return action
#
#
#
# # 执行游戏并记录整条路径
# def play_game(env, Q, temperature=1.0, max_steps=200):  #softmax策略
# # def play_game(env, Q, N, t, c=1.0, max_steps=200):        #UCB策略
#     state = env.reset()
#     episode = []
#     finished = False
#     step = 0
#
#     while not finished:
#         action = select_action_softmax(state, Q, temperature)  # 使用Softmax策略
#         # action = select_action_ucb(state, Q, N, t, c)  # 使用UCB策略
#         next_state, reward, finished = env.step(action)
#         experience = (state, action, finished, reward)
#         episode.append(experience)
#         if step >= max_steps:
#             break
#         state = next_state
#         step += 1
#
#     return np.array(episode, dtype=object)
#
# # 计算滑动平均
# def moving_average(data, window_size=5):
#     return np.convolve(data, np.ones(window_size) / window_size, mode='valid')
#
# # 蒙特卡罗强化学习
# def monte_carlo(env, episodes=10000, test_policy_freq=1000, c=1.0):
#     nS, nA = 16, 4
#     Q = np.zeros((nS, nA), dtype=np.float64)
#     # N = np.zeros((nS, nA), dtype=np.int32)  # ucb策略新增
#     returns = {}
#     success_rate = []
#
#     # 创建温度递减数组（对数空间）
#     temp_schedule = np.logspace(0, -4, episodes)  # softmax
#
#     for i in range(episodes):
#         temperature = max(0.01, temp_schedule[i])    # softmax
#         # t = i + 1  # 当前回合数，避免 log(0)             # UCB策略新增
#
#         # 玩一局游戏
#         episode = play_game(env, Q, temperature)  # softmax
#         # episode = play_game(env, Q, N, t, c)       # UCB策略
#         visited = np.zeros((nS, nA), dtype=bool)
#
#         for t, (state, action, _, _) in enumerate(episode):
#             state_action = (state, action)
#             if not visited[state][action]:
#                 visited[state][action] = True
#                 discount = np.array([0.9 ** i for i in range(len(episode[t:]))])
#                 reward = episode[t:, -1]
#                 G = np.sum(discount * reward)
#                 if returns.get(state_action):
#                     returns[state_action].append(G)
#                 else:
#                     returns[state_action] = [G]
#
#                 Q[state][action] = np.mean(returns[state_action])
#                 # N[state][action] += 1  # ucb策略新增
#
#         if i % test_policy_freq == 0:
#             pi = lambda s: np.argmax(Q[s])
#             success = test_game(env, pi)
#             success_rate.append(success)
#             print("Test episode {} Reaches goal {:.2f}%.".format(i, success * 100))
#
#     final_policy = lambda s: np.argmax(Q[s])
#     return final_policy, Q, success_rate
#
# if __name__ == '__main__':
#     env = FrozenLake()
#     policy_mc, Q, success_rate = monte_carlo(env, episodes=50000, c=2.0)
#     print_policy(policy_mc)
#     print('Reaches goal {:.2f}%. '.format(test_game(env, policy_mc) * 100))
#
#     # # 调整 c 的值
#     # c_values = [0.5, 1.0, 2.0, 3.0, 4.0]
#     # for c in c_values:
#     #     policy_mc, Q, success_rate = monte_carlo(env, episodes=50000, c=c)
#     #     print(f"Exploration factor c = {c}")
#     #     print_policy(policy_mc)
#     #     print(f'Reaches goal {test_game(env, policy_mc) * 100:.2f}%. ')
#
#     # 成功率折线图
#     x = np.arange(0, len(success_rate)) * 1000  # 每1000回合测试
#
#     plt.figure(figsize=(10, 5))
#     plt.plot(x, success_rate, label='Success Rate', alpha=0.5)
#
#     ma = moving_average(success_rate, 5)
#     plt.plot(x[len(x) - len(ma):], ma, label='Moving Average', linewidth=3)
#
#     plt.xlabel('Training Episodes')
#     plt.ylabel('Success Rate')
#     plt.title('Policy Performance During Training (softmax Strategy)')
#     plt.legend()
#     plt.grid(True)
#     plt.tight_layout()
#     plt.show()
