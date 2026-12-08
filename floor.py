import numpy as np

def counts_and_sums(actions, rewards, k):
    one_hot = np.eye(k)[actions]
    counts_after = np.cumsum(one_hot, axis=0)
    start_step = np.zeros((1, k))
    n = np.concatenate([start_step, counts_after[:-1]], axis=0)

    reward_grid = one_hot * rewards[:, None]
    sum_after = np.cumsum(reward_grid, axis=0)
    r = np.concatenate([start_step, sum_after[:-1]], axis=0)
    return n, r

def posterior(N, R, sigma):
    precision = 1 + N / sigma**2
    centre = (R / sigma**2) / precision
    std = 1 / np.sqrt(precision)
    return centre, std

def oracle_probs(centre, std, rng, n_samples=1000):
    steps, k = centre.shape
    samples = rng.normal(centre, std, size=(n_samples,steps, k))
    winners = np.argmax(samples, axis=-1)
    probs = np.eye(k)[winners].mean(axis=0)
    return probs


def floor_for_task(actions, rewards, sigma, k, rng, n_samples=1000):
    steps = len(actions)
    N, R = counts_and_sums(actions, rewards, k)
    centre, std = posterior(N, R, sigma)
    probs = oracle_probs(centre, std, rng, n_samples)
    chosen = probs[np.arange(steps), actions]
    chosen = np.maximum(chosen, 1 / n_samples)
    return np.mean(-np.log(chosen))