import random
import numpy as np


class FrozenLake:
    def __init__(self):
        self.reset()
        self.set_tran()

    # 重新设定环境
    def reset(self):
        self.position = 0  # 设定 Agent 的初始化位置
        self.set_map()  # 执行环境状态设定
        return self.position

    def set_map(self):
        self.map = list(range(16))  # 创建一个包含 16 个元素的列表，表示 4×4 网格的地图。
        self.map[self.position] = "*"


    def show(self):
        self.set_map()
        print(f"state: {self.position}")
        for i, s in enumerate(self.map):
            print("| ", end="")
            if s == "*":
                print(s, end="  ")
            else:
                print(str(s).zfill(2), end=" ")
            if (i + 1) % 4 == 0: print("|")

    def step(self, action):
        node = self.transition[self.position][action]
        probs, states, rewards, dones = zip(*node)
        choice = random.choices(population=states, weights=probs, k=1)[0]
        i = states.index(choice)
        self.position = states[i]
        return states[i], rewards[i], dones[i]

    def set_tran(self):
        self.transition = {
            #状态0
            0: {
                0: [(0.6666666666666666, 0, 0.0, False),  # 66.6% 概率不动 (撞墙)
                    (0.3333333333333333, 4, 0.0, False)  # 33.3% 概率向下
                    ],
                1: [(0.3333333333333333, 0, 0.0, False),  # 33.3% 概率不动
                    (0.3333333333333333, 4, 0.0, False),
                    (0.3333333333333333, 1, 0.0, False)
                    ],
                2: [(0.3333333333333333, 4, 0.0, False),
                    (0.3333333333333333, 1, 0.0, False),
                    (0.3333333333333333, 0, 0.0, False)
                    ],
                3: [(0.3333333333333333, 1, 0.0, False),
                    (0.6666666666666666, 0, 0.0, False)
                    ]
            },
            # 状态1
            1: {
                0: [(0.3333333333333333, 1, 0.0, False),
                    (0.3333333333333333, 0, 0.0, False),
                    (0.3333333333333333, 5, 0.0, True)
                    ],
                1: [(0.3333333333333333, 0, 0.0, False),
                    (0.3333333333333333, 5, 0.0, True),
                    (0.3333333333333333, 2, 0.0, False)
                    ],
                2: [(0.3333333333333333, 5, 0.0, True),
                    (0.3333333333333333, 2, 0.0, False),
                    (0.3333333333333333, 1, 0.0, False)
                    ],
                3: [(0.3333333333333333, 2, 0.0, False),
                    (0.3333333333333333, 1, 0.0, False),
                    (0.3333333333333333, 0, 0.0, False)
                    ]
            },
            2: {
                0: [(0.3333333333333333, 2, 0.0, False),
                    (0.3333333333333333, 1, 0.0, False),
                    (0.3333333333333333, 6, 0.0, False)
                    ],
                1: [(0.3333333333333333, 1, 0.0, False),
                    (0.3333333333333333, 6, 0.0, False),
                    (0.3333333333333333, 3, 0.0, False)
                    ],
                2: [(0.3333333333333333, 6, 0.0, False),
                    (0.3333333333333333, 3, 0.0, False),
                    (0.3333333333333333, 2, 0.0, False)
                    ],
                3: [(0.3333333333333333, 3, 0.0, False),
                    (0.3333333333333333, 2, 0.0, False),
                    (0.3333333333333333, 1, 0.0, False)
                    ]
            },
            3: {
                0: [(0.3333333333333333, 3, 0.0, False),
                    (0.3333333333333333, 2, 0.0, False),
                    (0.3333333333333333, 7, 0.0, True)
                    ],
                1: [(0.3333333333333333, 2, 0.0, False),
                    (0.3333333333333333, 7, 0.0, True),
                    (0.3333333333333333, 3, 0.0, False)
                    ],
                2: [(0.3333333333333333, 7, 0.0, True),
                    (0.6666666666666666, 3, 0.0, False)
                    ],
                3: [(0.6666666666666666, 3, 0.0, False),
                    (0.3333333333333333, 2, 0.0, False)
                    ]
            },
            4: {
                0: [(0.3333333333333333, 0, 0.0, False),
                    (0.3333333333333333, 4, 0.0, False),
                    (0.3333333333333333, 8, 0.0, False)
                    ],
                1: [(0.3333333333333333, 4, 0.0, False),
                    (0.3333333333333333, 8, 0.0, False),
                    (0.3333333333333333, 5, 0.0, True)
                    ],
                2: [(0.3333333333333333, 8, 0.0, False),
                    (0.3333333333333333, 5, 0.0, True),
                    (0.3333333333333333, 0, 0.0, False)
                    ],
                3: [(0.3333333333333333, 5, 0.0, True),
                    (0.3333333333333333, 0, 0.0, False),
                    (0.3333333333333333, 4, 0.0, False)
                    ]
            },
            5: {
                0: [(1.0, 5, 0, True)],
                1: [(1.0, 5, 0, True)],
                2: [(1.0, 5, 0, True)],
                3: [(1.0, 5, 0, True)]
            },
            6: {
                0: [(0.3333333333333333, 2, 0.0, False),
                    (0.3333333333333333, 5, 0.0, True),
                    (0.3333333333333333, 10, 0.0, False)
                    ],
                1: [(0.3333333333333333, 5, 0.0, True),
                    (0.3333333333333333, 10, 0.0, False),
                    (0.3333333333333333, 7, 0.0, True)
                    ],
                2: [(0.3333333333333333, 10, 0.0, False),
                    (0.3333333333333333, 7, 0.0, True),
                    (0.3333333333333333, 2, 0.0, False)
                    ],
                3: [(0.3333333333333333, 7, 0.0, True),
                    (0.3333333333333333, 2, 0.0, False),
                    (0.3333333333333333, 5, 0.0, True)
                    ]
            },
            7: {
                0: [(1.0, 7, 0, True)],
                1: [(1.0, 7, 0, True)],
                2: [(1.0, 7, 0, True)],
                3: [(1.0, 7, 0, True)]
            },
            # 8: {
            #     0: [(0.3333333333333333, 4, 0.0, False),
            #         (0.3333333333333333, 8, 0.0, False),
            #         (0.3333333333333333, 12, 0.0, True)
            #         ],
            #     1: [(0.3333333333333333, 8, 0.0, False),
            #         (0.3333333333333333, 12, 0.0, True),
            #         (0.3333333333333333, 9, 0.0, False)
            #         ],
            #     2: [(0.3333333333333333, 12, 0.0, True),
            #         (0.3333333333333333, 9, 0.0, False),
            #         (0.3333333333333333, 4, 0.0, False)
            #         ],
            #     3: [(0.3333333333333333, 9, 0.0, False),
            #         (0.3333333333333333, 4, 0.0, False),
            #         (0.3333333333333333, 8, 0.0, False)
            #         ]
            # },

            8: {  #洞
                0: [(1.0, 8, 0.0, True)],
                1: [(1.0, 8, 0.0, True)],
                2: [(1.0, 8, 0.0, True)],
                3: [(1.0, 8, 0.0, True)]
            },




            9: {
                0: [(0.3333333333333333, 5, 0.0, True),
                    (0.3333333333333333, 8, 0.0, False),
                    (0.3333333333333333, 13, 0.0, False)
                    ],
                1: [(0.3333333333333333, 8, 0.0, False),
                    (0.3333333333333333, 13, 0.0, False),
                    (0.3333333333333333, 10, 0.0, False)
                    ],
                2: [(0.3333333333333333, 13, 0.0, False),
                    (0.3333333333333333, 10, 0.0, False),
                    (0.3333333333333333, 5, 0.0, True)
                    ],
                3: [(0.3333333333333333, 10, 0.0, False),
                    (0.3333333333333333, 5, 0.0, True),
                    (0.3333333333333333, 8, 0.0, False)
                    ]
            },
            10: {
                0: [(0.3333333333333333, 6, 0.0, False),
                    (0.3333333333333333, 9, 0.0, False),
                    (0.3333333333333333, 14, 0.0, False)
                    ],
                1: [(0.3333333333333333, 9, 0.0, False),
                    (0.3333333333333333, 14, 0.0, False),
                    (0.3333333333333333, 11, 0.0, True)
                    ],
                2: [(0.3333333333333333, 14, 0.0, False),
                    (0.3333333333333333, 11, 0.0, True),
                    (0.3333333333333333, 6, 0.0, False)
                    ],
                3: [(0.3333333333333333, 11, 0.0, True),
                    (0.3333333333333333, 6, 0.0, False),
                    (0.3333333333333333, 9, 0.0, False)
                    ]
            },
            11: {
                0: [(1.0, 11, 0, True)],
                1: [(1.0, 11, 0, True)],
                2: [(1.0, 11, 0, True)],
                3: [(1.0, 11, 0, True)]
            },
            12: {
                0: [(1.0, 12, 0, True)],
                1: [(1.0, 12, 0, True)],
                2: [(1.0, 12, 0, True)],
                3: [(1.0, 12, 0, True)]
            },
            13: {
                0: [(0.3333333333333333, 12, 0.0, True),
                    (0.3333333333333333, 9, 0.0, False),
                    (0.3333333333333333, 13, 0.0, False)
                    ],
                1: [(0.3333333333333333, 13, 0.0, False),
                    (0.3333333333333333, 12, 0.0, True),
                    (0.3333333333333333, 14, 0.0, False)
                    ],
                2: [(0.3333333333333333, 14, 0.0, False),
                    (0.3333333333333333, 13, 0.0, False),
                    (0.3333333333333333, 9, 0.0, False)
                    ],
                3: [(0.3333333333333333, 9, 0.0, False),
                    (0.3333333333333333, 12, 0.0, True),
                    (0.3333333333333333, 14, 0.0, False)
                    ]
            },
            14: {
                0: [(0.3333333333333333, 10, 0.0, False),
                    (0.3333333333333333, 13, 0.0, False),
                    (0.3333333333333333, 14, 0.0, False)
                    ],
                1: [(0.3333333333333333, 13, 0.0, False),
                    (0.3333333333333333, 14, 0.0, False),
                    (0.3333333333333333, 15, 1.0, True)
                    ],
                2: [(0.3333333333333333, 14, 0.0, False),
                    (0.3333333333333333, 15, 1.0, True),
                    (0.3333333333333333, 10, 0.0, False)
                    ],
                3: [(0.3333333333333333, 15, 1.0, True),
                    (0.3333333333333333, 10, 0.0, False),
                    (0.3333333333333333, 13, 0.0, False)
                    ]
            },
            15: {
                0: [(1.0, 15, 0, True)],
                1: [(1.0, 15, 0, True)],
                2: [(1.0, 15, 0, True)],
                3: [(1.0, 15, 0, True)]
            }

        }

#Action：0: left, 1: down, 2:right, 3:up

# class Random_Agent:
#     def __init__(self):
#         self.policy_dict = {k: random.choices(range(4), k=1)[0] for k in range(16)}
#
#     def action(self, state):
#         return self.policy_dict[state]


class Human_Agent:
    def __init__(self):
        LEFT, DOWN, RIGHT, UP = range(4)
        self.policy_dict = {
            0: RIGHT, 1: RIGHT, 2: DOWN, 3: LEFT,
            4: DOWN, 5: LEFT, 6: DOWN, 7: LEFT,
            8: RIGHT, 9: RIGHT, 10: DOWN, 11: LEFT,
            12: LEFT, 13: RIGHT, 14: RIGHT, 15: LEFT
        }

    def action(self, state):
        return self.policy_dict[state]



def game_return(env, pi, n_episodes=10):
    output = []
    for _ in range(n_episodes):
        result = []
        state= env.reset()
        Done = False
        while not Done:
            action = pi(state)
            state, reward, Done = env.step(action)
            result.append(reward)
        output.append(result)
    return output

def mean_return(env, pi, state0, n_episodes=100, max_steps=100):
        results = []
        for _ in range(n_episodes):
            env.position = state = state0
            Done = False
            steps = 0
            results.append(0.0)
            while not Done and steps < max_steps:
                action = pi(state)
                state, reward, Done = env.step(action)
                results[-1] += reward
                steps += 1
        return np.mean(results)

def evaluate_game(env, pi, n_episodes=100, max_steps=100):
    results = []
    for _ in range(n_episodes):
        state = env.reset()
        Done = False
        steps = 0
        while not Done and steps < max_steps:
            action = pi(state)
            state, reward, Done = env.step(action)
            steps += 1
        results.append(reward > 0)
    return np.sum(results) / len(results)

def policy_evaluation(pi, P, gamma=1.0, theta=1e-10):
    prev_V = np.zeros(len(P), dtype=np.float64)
    while True:
        V = np.zeros(len(P), dtype=np.float64)
        for s in range(len(P)):
            for prob, next_state, reward, done in P[s][pi(s)]:
                V[s] += prob * (reward + gamma * prev_V[next_state] * (not done))
        if np.max(np.abs(prev_V - V)) < theta:
            break
        prev_V = V.copy()
    return V

def Q_function(V, P, gamma=1.0):
    Q = np.zeros((len(P), len(P[0])), dtype=np.float64)
    for s in range(len(P)):
        for a in range(len(P[s])):
            for prob, next_state, reward, done in P[s][a]:
                Q[s][a] += prob * (reward + gamma * V[next_state] * (not done))
    return Q

def policy_improvement(V, P, gamma=1.0):
    Q = np.zeros((len(P), len(P[0])), dtype=np.float64)
    for s in range(len(P)):
        for a in range(len(P[s])):
            for prob, next_state, reward, done in P[s][a]:
                Q[s][a] += prob * (reward + gamma * V[next_state] * (not done))
    new_pi = lambda s: {s:a for s, a in enumerate(np.argmax(Q, axis=1))}[s]
    return new_pi

def print_policy(pi, n_cols=4):
    print("Policy:")
    arrs = {k:v for k,v in enumerate(('<', 'v', '>', '^'))}
    nS = 16
    for s in range(nS):
        a = pi(s)
        print("| ", end="")
        if s in [5,7,11,12,15]:
            print("".rjust(9), end=" ")
        else:
            print(str(s).zfill(2), arrs[a].rjust(6), end=" ")
        if (s + 1) % n_cols == 0: print("|")

def test_game(env,pi,n_episodes=100,max_steps=100):
    results = []
    for i in range(n_episodes):
        state = env.reset()
        #print(f"----episodes:{i+1},initial state:{state}----")
        Done = False
        steps = 0
        while not Done and steps < max_steps:
            action = pi(state)
            #print(f"state:{state},action:{action}",end=",")
            state, reward, Done = env.step(action)
            # if Done:
            #     print(f"next state:{state},Done")
            # else:
            #     print(f"next state:{state}")
            steps += 1
        results.append(reward>0)
    return np.sum(results)/len(results)

#策略迭代
def policy_iteration(P, gamma=1.0, theta=1e-10):
    random_actions = np.random.choice(4, 16)
    pi = lambda s: {s:a for s, a in enumerate(random_actions)}[s]
    while True:
        old_pi = {s:pi(s) for s in range(len(P))}
        V = policy_evaluation(pi, P, gamma, theta)
        pi = policy_improvement(V, P, gamma)
        if old_pi == {s:pi(s) for s in range(len(P))}:
            break
    return V, pi


#
# if __name__ == '__main__':
#     env = FrozenLake()
#     agent = Human_Agent()
#
#     print_policy(agent.action)

    # results = game_return(env, agent.action)
    # for row in results:
    #     print(*row)

    # print(f"state0=0 ：{mean_return(env, agent.action, state0=0, n_episodes=10000)}")
    # print(f"state0=10：{mean_return(env, agent.action, state0=10, n_episodes=10000)}")
    # print(f"state0=14：{mean_return(env, agent.action, state0=14, n_episodes=10000)}")


# if __name__ == '__main__':
#     env = FrozenLake()
#     env.show()
#     print('one step:',env.step(1))
#     env.show()
#
#     agent = Random_Agent()
#     print(evaluate_game(env, agent.action))

    # Value = policy_evaluation(agent.action, env.transition)
    # # print(Value.reshape(4, 4))
    # print( Q_function(Value, env.transition))
    #
    #
    # # new_policy = policy_improvement(Value, env.transition)
    # # print_policy(agent.action)
    # # print_policy(new_policy)
    #
    # # print(test_game(env, Pi))
    # # print(test_game(env, new_policy))
    #
    #
    # V, Pi = policy_iteration(env.transition)
    # # print_policy(Pi)
    # # print(Value.reshape(4, 4))
    # # print(test_game(env, Pi))
    # print(Q_function(V, env.transition))
    #
    #
    # # Value, Pi = policy_iteration(env.transition)
    # # for s0 in [0, 10, 14]:
    # #     avg_r = mean_return(env, Pi, state0=s0)
    # #     print(f"初始状态 {s0} 的平均回报：{avg_r:.4f}")
    # #     print(test_game(env, Pi))
    #
    #


if __name__ == '__main__':
    env = FrozenLake()
    human_agent = Human_Agent()

    # 计算 Human_Agent 策略的 Q 函数
    V_human = policy_evaluation(human_agent.action, env.transition)
    Q_human = Q_function(V_human, env.transition)

    # 策略迭代
    V_optimal, Pi_optimal = policy_iteration(env.transition)

    # 计算最优策略的 Q 函数
    Q_optimal = Q_function(V_optimal, env.transition)

    # 输出 Human_Agent 策略的 Q 函数表格
    print("Q-function for Human Agent:")
    for s in range(16):
        print(f"State {s}:")
        for a in range(4):
            print(f"  Action {a}: {Q_human[s][a]:.4f}")

    # 输出最优策略的 Q 函数表格
    print("\nQ-function for Optimal Policy:")
    for s in range(16):
        print(f"State {s}:")
        for a in range(4):
            print(f"  Action {a}: {Q_optimal[s][a]:.4f}")

    # 输出 Human_Agent 策略
    print("\nPolicy for Human Agent:")
    print_policy(human_agent.action)

    # 输出最优策略
    print("\nPolicy for Optimal Policy:")
    print_policy(Pi_optimal)
