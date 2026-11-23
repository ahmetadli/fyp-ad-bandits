import numpy as np
import matplotlib.pyplot as plt

from agents import RandomAgent, GaussianTS
from bandit import GaussianBandit

SEED = 42
SIGMA = 0.001
STEPS = 200
K = 5

def run_episode(agent, bandit, num_steps):
    history = []
    running_regret_total = 0
    for _ in range(num_steps):
        action = agent.select_action()
        reward = bandit.pull(action)
        agent.update(action, reward)
        regret = bandit.best_mean() - bandit.means[action]
        running_regret_total += regret
        history.append(running_regret_total)

    return history


def main():
    env_rng = np.random.default_rng(SEED)
    agent_rng = np.random.default_rng(SEED + 1000)
    random_agent = RandomAgent(K, rng=agent_rng)
    oracleTS_agent = GaussianTS(K, SIGMA, rng=agent_rng)
    gaussian_bandit = GaussianBandit(K, SIGMA, rng=env_rng)

    history = run_episode(oracleTS_agent, gaussian_bandit, STEPS)
    print(history[-1])

    plt.plot(history)
    plt.xlabel("step")
    plt.ylabel("cumulative regret")
    plt.show()

if __name__ == "__main__":
    main()