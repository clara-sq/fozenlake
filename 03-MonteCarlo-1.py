from FrozenLake import FrozenLake, print_policy, test_game

import numpy as np
import matplotlib
# matplotlib.use('TkAgg')


#策略选择函数
def select_action(state, Q, mode="both"):
    if mode == "explore":
        return np.random.randint(len(Q[state]))
    if mode == "exploit":
        return np.argmax(Q[state])
    if mode == "both":
        if np.random.random() > 0.5:
            return np.argmax(Q[state])
        else:
            return np.random.randint(len(Q[state]))

#执行游戏并记录整条路径
def play_game(env, Q, max_steps=200):
    state = env.reset()
    episode = []
    finished = False
    step = 0

    while not finished:
        action = select_action(state, Q, mode="both")
        next_state, reward, finished = env.step(action)
        experience = (state, action, finished, reward)
        episode.append(experience)
        if step >= max_steps:
            break
        state = next_state
        step += 1

    return np.array(episode, dtype=object)

#蒙特卡罗强化学习
def monte_carlo(env, episodes=10000, test_policy_freq=1000):
    nS, nA = 16, 4
    Q = np.zeros((nS, nA), dtype=np.float64)
    returns = { }

    for i in range(episodes):
        episode = play_game(env, Q)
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

                Q[state][action] = sum(returns[state_action]) / len(returns[state_action])
                # Q[state][action] = Q[state][action] + 1/len(returns[state_action]) * (G - Q[state][action])
        pi = lambda s: {s: a for s, a in enumerate(np.argmax(Q, axis=1))}[s]

        if i % test_policy_freq == 0:
            print("Test episode {} Reaches goal {:.2f}%. ".format
                  (i, test_game(env, pi) * 100))

    # 训练完毕后，提取最终策略
    final_policy = lambda s: {s: a for s, a in enumerate(np.argmax(Q, axis=1))}[s]
    return final_policy, Q




if __name__ == '__main__':
    env = FrozenLake()
    policy_mc, Q = monte_carlo(env, episodes=20000)
    print_policy(policy_mc)
    print('Reaches goal {:.2f}%. '.format(test_game(env, policy_mc) * 100))
