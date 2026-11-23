import numpy as np
import os
from agents import GaussianTS
from bandit import GaussianBandit
from run import run_episode

noises = [0.1, 0.5, 2.0]
K = 5
STEPS = 200
NUM_SEEDS = 50
results = np.zeros((len(noises), len(noises), NUM_SEEDS, STEPS))

print("real σ // assumed σ: ", noises)
for i, env_sigma in enumerate(noises):
    row = []
    for j, agent_sigma in enumerate(noises):
        regrets = []
        for seed in range(NUM_SEEDS):
            env_rng = np.random.default_rng(seed)
            agent_rng = np.random.default_rng(seed + 1000)
            agent = GaussianTS(K, agent_sigma, rng=agent_rng)
            gaussian_bandit = GaussianBandit(K, env_sigma, rng=env_rng)
            history = run_episode(agent, gaussian_bandit, STEPS)
            regrets.append(history[-1])
            results[i, j, seed] = history

        row.append(round(float(np.mean(regrets)),2))
    print(env_sigma, row)



os.makedirs("results", exist_ok=True)
np.savez(
    "results/sigma_grid_200steps.npz",
    regrets=results,
    noises=noises,
    k=K,
    steps=STEPS,
    num_seeds=NUM_SEEDS,
)
