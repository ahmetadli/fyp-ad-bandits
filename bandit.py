import numpy as np

class GaussianBandit:
    def __init__(self, k, sigma, rng):
        self.k = k          # number of arms
        self.sigma = sigma  # noise level
        self.rng = rng      # random number generator
        self.means = self.rng.normal(0, 1, self.k)

    def pull(self, a):
        mean = self.means[a]
        noise = self.rng.normal(0, self.sigma)
        return mean + noise


    def best_mean(self):
        return np.max(self.means)


def make_random_task(k, rng, sigma_min=0.1, sigma_max=2.0):
    log_sigma = rng.uniform(np.log(sigma_min), np.log(sigma_max))
    sigma = np.exp(log_sigma)
    return GaussianBandit(k, sigma, rng)

