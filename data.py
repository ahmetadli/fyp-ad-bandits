from dataclasses import dataclass, asdict
import numpy as np
from bandit import make_random_task
from agents import GaussianTS
from run import record_episode
import os
import json

@dataclass
class DataConfig:
    name: str
    num_tasks: int
    seed_start: int
    k: int = 5
    steps: int = 200
    sigma_min: float = 0.1
    sigma_max: float = 2.0


def generate_dataset(config: DataConfig):
    actions = np.zeros((config.num_tasks, config.steps), dtype=int)
    rewards = np.zeros((config.num_tasks, config.steps))
    sigmas = np.zeros(config.num_tasks)
    means = np.zeros((config.num_tasks, config.k))

    for i in range(config.num_tasks):
        seed = config.seed_start + i
        env_rng = np.random.default_rng([seed, 0])
        agent_rng = np.random.default_rng([seed, 1])
        random_task = make_random_task(config.k, env_rng, sigma_min=config.sigma_min, sigma_max=config.sigma_max)
        oracle_agent = GaussianTS(config.k, random_task.sigma, agent_rng)
        a, r = record_episode(oracle_agent, random_task, config.steps)
        actions[i, :] = a
        rewards[i, :] = r
        sigmas[i] = random_task.sigma
        means[i, :] = random_task.means

    return actions, rewards, sigmas, means

def save_dataset(config, actions, rewards, sigmas, means):
    os.makedirs(f"data/{config.name}", exist_ok=True)
    np.savez(f"data/{config.name}/dataset.npz", actions=actions, rewards=rewards,sigmas=sigmas, means=means)
    with open(f'data/{config.name}/config.json', 'w') as f:
        json.dump(asdict(config), f, indent=2)

def load_dataset(name):
    data =  np.load(f"data/{name}/dataset.npz")
    actions = data["actions"]
    rewards = data["rewards"]
    sigmas = data["sigmas"]
    means = data["means"]
    with open(f'data/{name}/config.json', 'r') as f:
        config = DataConfig(**json.load(f))
    return config, actions, rewards, sigmas, means