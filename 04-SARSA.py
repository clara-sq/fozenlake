import numpy as np
from matplotlib import pyplot as plt
from FrozenLake import FrozenLake, test_game
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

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


def decay_schedule(init_value, min_value, decay_ratio, max_steps, log_start=-2, log_base=10):
    decay_steps = int(max_steps * decay_ratio)
    rem_steps = max_steps - decay_steps
    values = np.logspace(log_start, 0, decay_steps, base=log_base, endpoint=True)[::-1]
    values = (values - values.min()) / (values.max() - values.min())
    values = (init_value - min_value) * values + min_value
    values = np.pad(values, (0, rem_steps), 'edge')
    return values

def select_action(state, Q, epsilon):
    if np.random.random() > epsilon:
        return np.argmax(Q[state])
    else:
        return np.random.randint(len(Q[state]))


def sarsa(env, episodes=100, gamma=0.9, test_policy_freq=1000):
    nS, nA = 16, 4
    Q = np.zeros((nS, nA), dtype=np.float64)
    alphas = decay_schedule(0.5, 0.01, 0.5, episodes)
    epsilons = decay_schedule(1, 0.01, 0.8, episodes)

    for i in range(episodes):
        state = env.reset()
        finished = False
        action = select_action(state, Q, epsilons[i])
        while not finished:
            next_state, reward, finished = env.step(action)
            next_action = select_action(next_state, Q, epsilons[i])
            target = reward + gamma * Q[next_state][next_action] * (not finished)
            error = target - Q[state][action]
            Q[state][action] = Q[state][action] + alphas[i] * error
            state, action = next_state, next_action

        pi = lambda s: {s: a for s, a in enumerate(np.argmax(Q, axis=1))}[s]

        if i % test_policy_freq == 0:
            print("Test episode {} Reaches goal {:.2f}%. ".format
                  (i, test_game(env, pi, ) * 100))

    return pi, Q


if __name__ == '__main__':
    env = FrozenLake()
    alphas = decay_schedule(0.1, 0.001, 0.5, 1000)
    # alphas = decay_schedule(0.1, 0.001, 0.5, 1000)
    plt.plot(alphas)
    plt.show()
