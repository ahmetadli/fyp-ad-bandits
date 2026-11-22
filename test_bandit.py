import numpy as np
from bandit import GaussianBandit, make_random_task
from agents import RandomAgent

rng = np.random.default_rng(1)

agent = RandomAgent(5, rng=rng)

choices = []

for _ in range(1000):
    choices.append(agent.select_action())

print(np.bincount(choices))