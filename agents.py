import numpy as np

"""
Agent selects actions randomly 
"""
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
class GaussianTS:
    def __init__(self, k, assumed_sigma, rng):
        self.k = k
        self.sigma = assumed_sigma
        self.rng = rng
        self.pull_count = np.zeros(k)
        self.reward_sum = np.zeros(k)

    def update(self, action, reward):
        self.reward_sum[action] += reward
        self.pull_count[action] += 1


    """
    Precision = 1 + N / σ²          -> N = number of pulls
    Centre = (R / σ²) / Precision   -> R = sum of the rewards
    STD = 1 / √Precision
    """
    def select_action(self):
        precision = 1 + self.pull_count / self.sigma**2
        centre = (self.reward_sum / self.sigma**2) / precision
        std = 1 / np.sqrt(precision)
        samples = self.rng.normal(centre, std)
        return np.argmax(samples)