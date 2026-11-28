import numpy as np
import os
from agents import GaussianTS, NIGTS, SharedNIGTS
from bandit import GaussianBandit
from run import run_episode

noises = [0.1, 0.5, 2.0]
K = 5
STEPS = 200
NUM_SEEDS = 50
results = np.zeros((len(noises), NUM_SEEDS, STEPS))

print("real σ SharedNIG TS mean final regret")
for i, env_sigma in enumerate(noises):
    regrets = []
    for seed in range(NUM_SEEDS):
        env_rng = np.random.default_rng(seed)
        agent_rng = np.random.default_rng(seed + 1000)
        agent = SharedNIGTS(K, agent_rng, mu0=0.0, lambda0=0.01, alpha0=1.0, beta0=0.2)
        gaussian_bandit = GaussianBandit(K, env_sigma, rng=env_rng)
        history = run_episode(agent, gaussian_bandit, STEPS)
        regrets.append(history[-1])
        results[i, seed] = history
    print(env_sigma, round(float(np.mean(regrets)), 2))

"""
os.makedirs("results", exist_ok=True)
np.savez(
    "results/nig_fixed_sigma_200steps.npz",
    regrets=results,
    noises=noises,
    k=K,
    steps=STEPS,
    num_seeds=NUM_SEEDS,
)
"""