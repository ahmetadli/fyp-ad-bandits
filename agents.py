import numpy as np


class RandomAgent:
    def __init__(self, k, rng):
        self.k = k
        self.rng = rng

    def select_action(self):
        return self.rng.integers(0, self.k)

    def update(self, action, reward):
        pass



"""
OracleTS the agent uses the same level of noise as the Gaussian Environment
"""
class OracleTS:
    def __init__(self, k, sigma, rng):
        self.k = k
        self.sigma = sigma
        self.rng = rng
        self.pull_count = np.zeros(k)
        self.reward_sum = np.zeros(k)

    def update(self, action, reward):
        self.reward_sum[action] += reward
        self.pull_count[action] += 1

    def select_action(self):
        precision = 1 + self.pull_count / self.sigma**2
        centre = (self.reward_sum / self.sigma**2) / precision
        std = 1 / np.sqrt(precision)
        samples = self.rng.normal(centre, std)
        return np.argmax(samples)