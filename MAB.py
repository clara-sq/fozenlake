
import numpy as np
import matplotlib.pyplot as plt
plt.switch_backend('TkAgg')

class BanditEnv:
    def __init__(self, p_dist, r_dist):
        self.p_dist = p_dist
        self.r_dist = r_dist
        self.n_bandits = len(p_dist)

    def step(self, action):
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

def pure_exploration(env, n_episodes=1000):
    Q = np.zeros((env.n_bandits), dtype=np.float64)
    N = np.zeros((env.n_bandits), dtype=np.int32)

    Qe = np.empty((n_episodes, env.n_bandits), dtype=np.float64)
    returns = np.empty(n_episodes, dtype=np.float64)
    actions = np.empty(n_episodes, dtype=np.int32)
    for e in range(n_episodes):
        action = np.random.randint(len(Q))
        _, reward, _, = env.step(action)
        N[action] += 1
        # moving average
        Q[action] = Q[action] + (reward - Q[action]) / N[action]

        Qe[e] = Q
        returns[e] = reward
        actions[e] = action
    episode_mean_reward = np.cumsum(returns) / (np.arange(n_episodes) + 1)
    return returns, Qe, actions, episode_mean_reward

def epsilon_greedy(env, epsilon=0.1, n_episodes=1000):
    Q = np.zeros((env.n_bandits), dtype=np.float64)
    N = np.zeros((env.n_bandits), dtype=np.int32)

    Qe = np.empty((n_episodes, env.n_bandits), dtype=np.float64)
    returns = np.empty(n_episodes, dtype=np.float64)
    actions = np.empty(n_episodes, dtype=np.int32)
    for e in range(n_episodes):
        if np.random.uniform() > epsilon:
            action = np.argmax(Q)
        else:
            action = np.random.randint(len(Q))

        _, reward, _ = env.step(action)
        N[action] += 1
        Q[action] = Q[action] + (reward - Q[action]) / N[action]

        Qe[e] = Q
        returns[e] = reward
        actions[e] = action
    episode_mean_reward = np.cumsum(returns) / (np.arange(len(returns)) + 1)
    return returns, Qe, actions, episode_mean_reward

if __name__ == '__main__':
    FourArmBanditEnv = BanditEnv(p_dist=[0.05, 0.1, 0.3, 0.2], r_dist=[1, 1, 1, 1])

    # returns, Qe, actions, mean_reward_pure_exp = pure_exploration(FourArmBanditEnv)
    # print(Qe)
    #
    # plt.plot(mean_reward_pure_exp)
    # plt.show()

    returns, Qe_epsilon, actions, mean_reward_epsilon = epsilon_greedy(FourArmBanditEnv)
    print(Qe_epsilon)
    plt.plot(mean_reward_epsilon)
    plt.show()