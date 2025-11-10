import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

class BanditEnv:
    def __init__(self, p_dist, r_dist):
        self.p_dist = p_dist #每台老虎机获胜的概率
        self.r_dist = r_dist #得到汇报的概率
        self.n_bandits = len(p_dist) #总共的老虎机台数

    def step(self, action): #action=0、1、2、3，看选哪一台
        reward = 0
        done = True
        if np.random.uniform() < self.p_dist[action]:
            if not isinstance(self.r_dist[action], list):
                reward = self.r_dist[action]
            else:
                reward = np.random.normal(self.r_dist[action][0], self.r_dist[action][1])
        return 0, reward, done

    def reset(self):
        return 0

#纯探索策略
# def pure_exploration(env, n_episodes=1000): #实验1000次
#         # np.zeros[]创造数组并归0
#         Q = np.zeros((env.n_bandits), dtype=np.float64) #每台（4台）老虎机获胜的概率，此时p_dist[]是未知
#         N = np.zeros((env.n_bandits), dtype=np.int32)   #每台老虎机被选中的次数。
#
#         Qe = np.empty((n_episodes, env.n_bandits), dtype=np.float64)  #1000*4的二维数组，有数值没归0
#         returns = np.empty(n_episodes, dtype=np.float64)  #记录每轮的回报
#         actions = np.empty(n_episodes, dtype=np.int32)  #记录每次的action：0/1/2/3
#         for e in range(n_episodes):
#             action = np.random.randint(len(Q)) #从Q中随机抽一个数字（即0/1/2/3中随机抽一个数字）
#             _, reward, _, = env.step(action) #此时action的获得的回报
#             N[action] += 1  #被抽到的action+1
#             # moving average（移动平均/增量平均）
#             Q[action] = Q[action] + (reward - Q[action]) / N[action]
#
#             Qe[e] = Q
#             returns[e] = reward
#             actions[e] = action
#             #从第1回合到第n回合的累计平均奖励
#         episode_mean_reward = np.cumsum(returns) / (np.arange(n_episodes) + 1)
#         return returns, Qe, actions, episode_mean_reward

#纯利用策略
# def pure_exploitation(env, n_episodes=1000):
#     Q = np.zeros((env.n_bandits), dtype=np.float64)
#     N = np.zeros((env.n_bandits), dtype=np.int32)
#
#     Qe = np.empty((n_episodes, env.n_bandits), dtype=np.float64)
#     returns = np.empty(n_episodes, dtype=np.float64)
#     actions = np.empty(n_episodes, dtype=np.int32)
#     for e in range(n_episodes):
#         #初始的Q都是0，所以首先会挑第一台，往后都是玩第一台
#         action = np.argmax(Q)
#         _, reward, _, = env.step(action)
#         N[action] += 1
#         Q[action] = Q[action] + (reward - Q[action]) / N[action]
#
#         Qe[e] = Q
#         returns[e] = reward
#         actions[e] = action
#     episode_mean_reward = np.cumsum(returns) / (np.arange(len(returns)) + 1)
#     return returns, Qe, actions, episode_mean_reward

#epsilon_greedy 策略：一种探索和利用平衡的思路
# def epsilon_greedy(env, epsilon=0.1, n_episodes=1000):
#     Q = np.zeros((env.n_bandits), dtype=np.float64)
#     N = np.zeros((env.n_bandits), dtype=np.int32)
#
#     Qe = np.empty((n_episodes, env.n_bandits), dtype=np.float64)
#     returns = np.empty(n_episodes, dtype=np.float64)
#     actions = np.empty(n_episodes, dtype=np.int32)
#     for e in range(n_episodes):
#         if np.random.uniform() > epsilon:
#             action = np.argmax(Q)
#         else:
#             action = np.random.randint(len(Q))
#
#         _, reward, _ = env.step(action)
#         N[action] += 1
#         Q[action] = Q[action] + (reward - Q[action]) / N[action]
#
#         Qe[e] = Q
#         returns[e] = reward
#         actions[e] = action
#     episode_mean_reward = np.cumsum(returns) / (np.arange(len(returns)) + 1)
#     return returns, Qe, actions, episode_mean_reward

# 进阶版本：线性递减 ε-greedy 策略
# def lin_dec_epsilon_greedy(env,
#                            init_epsilon=1.0, #全是探索
#                            min_epsilon=0.01, #最少还是要有1%的探索
#                            decay_ratio=0.01, #每次少1%
#                            n_episodes=1000):
#     Q = np.zeros((env.n_bandits), dtype=np.float64)
#     N = np.zeros((env.n_bandits), dtype=np.int32)
#
#     Qe = np.empty((n_episodes, env.n_bandits), dtype=np.float64)
#     returns = np.empty(n_episodes, dtype=np.float64)
#     actions = np.empty(n_episodes, dtype=np.int32)
#     for e in range(n_episodes):
#         decay_episodes = e * decay_ratio
#         epsilon = init_epsilon - decay_episodes
#         epsilon = max(epsilon, min_epsilon) #探索的值会越来越小，当小于min_epsilon时，便选择min_epsilon
#         if np.random.uniform() > epsilon:
#             action = np.argmax(Q)
#         else:
#             action = np.random.randint(len(Q))
#
#         _, reward, _ = env.step(action)
#         N[action] += 1
#         Q[action] = Q[action] + (reward - Q[action]) / N[action]
#
#         Qe[e] = Q
#         returns[e] = reward
#         actions[e] = action
#     episode_mean_reward = np.cumsum(returns) / (np.arange(len(returns)) + 1)
#     return returns, Qe, actions, episode_mean_reward

#Softmax策略
# def softmax_strategy(env, min_temp = 0.01, n_episodes = 1000):
#     Q = np.zeros((env.n_bandits), dtype=np.float64)
#     N = np.zeros((env.n_bandits), dtype=np.int32)
#
#     Qe = np.empty((n_episodes, env.n_bandits), dtype=np.float64)
#     returns = np.empty(n_episodes, dtype=np.float64)
#     actions = np.empty(n_episodes, dtype=np.int32)
#     temp = np.logspace(0, -4, n_episodes)  #10的0次方、10的-4次方，指数下降；会得到1000个数据
#     for e in range(n_episodes):
#         temp_value = max(temp[e], min_temp)
#         scaled_Q = Q / temp_value
#         norm_Q = scaled_Q - np.max(scaled_Q)
#         exp_Q = np.exp(norm_Q)
#         probs = exp_Q / np.sum(exp_Q)
#
#         #action表示抽到哪一台
#         action = np.random.choice(np.arange(len(probs)), size=1, p=probs)[0] #size=1表示抽一台
#
#         _, reward, _ = env.step(action)
#         N[action] += 1
#         Q[action] = Q[action] + (reward - Q[action])/N[action]
#         Qe[e] = Q
#         returns[e] = reward
#         actions[e] = action
#     episode_mean_reward = np.cumsum(returns) / (np.arange(len(returns)) + 1)
#     return returns, Qe, actions,episode_mean_reward

#UCB Strategy
def upper_confidence_bound(env, c=0.5, n_episodes=1000):
    Q = np.zeros((env.n_bandits), dtype=np.float64)
    N = np.zeros((env.n_bandits), dtype=np.int32)

    Qe = np.empty((n_episodes, env.n_bandits), dtype=np.float64)
    returns = np.empty(n_episodes, dtype=np.float64)
    actions = np.empty(n_episodes, dtype=np.int32)
    for e in range(n_episodes):
        action = e
        if e >= len(Q):
            U = c * np.sqrt(np.log(e) / N)
            action = np.argmax(Q + U)

        _, reward, _ = env.step(action)
        N[action] += 1
        Q[action] = Q[action] + (reward - Q[action]) / N[action]

        Qe[e] = Q
        returns[e] = reward
        actions[e] = action
    episode_mean_reward = np.cumsum(returns) / (np.arange(len(returns)) + 1)
    return returns, Qe, actions, episode_mean_reward


if __name__ == '__main__':
    FourArmBanditEnv = BanditEnv(p_dist=[0.05, 0.1, 0.3, 0.2], r_dist=[1, 1, 1, 1])  #四臂老虎机，第一台获胜的概率是0.05，第二台是0.1.。。

   # ------ Pure exploration ------
   #  returns, Qe, actions, mean_reward_pure_exp = pure_exploration(FourArmBanditEnv)
   #  print(Qe)
   #  plt.plot(mean_reward_pure_exp)
   #  plt.show()

    # ------ Pure exploitation ------
    # _, Qe_pure_exploitation, _, mean_reward_pure_exploitation = pure_exploitation(FourArmBanditEnv)
    # print(Qe_pure_exploitation)
    # plt.plot(mean_reward_pure_exploitation)
    # plt.show()

    # ------ epsilon_greedy ------
    # returns, Qe_epsilon, actions, mean_reward_epsilon = epsilon_greedy(FourArmBanditEnv)
    # print(Qe_epsilon)
    # plt.plot(mean_reward_epsilon)
    # plt.show()

    #线性递减ε-greedy 策略
    # returns, Qe_dec_epsilon, actions, mean_reward_dec_epsilon = lin_dec_epsilon_greedy(FourArmBanditEnv)
    # print(Qe_dec_epsilon)
    # plt.plot(mean_reward_dec_epsilon)
    # plt.show()

    #Softmax 策略
    # FourArmBanditEnv = BanditEnv(p_dist=[0.05, 0.1, 0.3, 0.2], r_dist=[1, 1, 1, 1])
    # _, Qe_softmax, _, mean_reward_softmax = softmax_strategy(FourArmBanditEnv)
    # print(Qe_softmax)
    # plt.plot(mean_reward_softmax)
    # plt.show()

    # UCB策略
    _, Qe_UCB, _, mean_reward_UCB = upper_confidence_bound(FourArmBanditEnv)
    print(Qe_UCB)
    plt.plot(mean_reward_UCB)
    plt.show()

