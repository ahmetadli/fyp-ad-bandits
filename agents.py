import numpy as np


class RandomAgent:
    def __init__(self, k, rng):
        self.k = k
        self.rng = rng

    def select_action(self):
        return self.rng.integers(0, self.k)

    def update(self, action, reward):
        pass