import numpy as np
from bandit import GaussianBandit, make_random_task


rng = np.random.default_rng(42)
for _ in range(1):
    task = make_random_task(5, rng)
    print(task.sigma)  # 1.016...
    print(task.means)  # its 5 true means
    print(task.pull(2))  # pull arm 2, get a reward
    print(task.best_mean())  # the best arm's mean