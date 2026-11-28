import json
from dataclasses import dataclass, asdict
from agents import RandomAgent, GaussianTS, NIGTS, SharedNIGTS
from bandit import GaussianBandit
from run import run_episode
import numpy as np
import os


@dataclass
class ExperimentConfig:
    name: str
    agents: list[str]
    env_sigmas: list[float]
    k: int = 5
    steps: int = 200
    num_seeds: int = 50


def make_agent(name, k, rng, env_sigma):
    if name == "random":
        return RandomAgent(k, rng)
    elif name == "oracle":
        return GaussianTS(k, env_sigma, rng=rng)
    elif name == "nig":
        return NIGTS(k, rng)
    elif name == "shared_nig":
        return SharedNIGTS(k, rng)
    else:
        raise ValueError(f"Unknown agent: {name}")


def run_experiment(config):
    results = np.zeros((len(config.agents), len(config.env_sigmas), config.num_seeds, config.steps))
    for a, agent_name in enumerate(config.agents):
        for s, env_sigma in enumerate(config.env_sigmas):
            print(f"Running experiment for {agent_name} with sigma {env_sigma}")
            for seed in range(config.num_seeds):
                env_rng = np.random.default_rng(seed)
                agent_rng = np.random.default_rng(seed + 1000)
                bandit = GaussianBandit(config.k, env_sigma, env_rng)
                agent = make_agent(agent_name, config.k, agent_rng, env_sigma)
                history = run_episode(agent, bandit, config.steps)
                results[a, s, seed] = history
    return results


def save_results(config, results):
    os.makedirs("results", exist_ok=True)

    np.savez(f"results/{config.name}.npz", regrets=results)

    with open(f'results/{config.name}.json', 'w') as f:
        json.dump(asdict(config), f, indent=2)

def load_results(name):
    data = np.load(f"results/{name}.npz")
    results = data["regrets"]
    with open(f'results/{name}.json', 'r') as f:
        config = ExperimentConfig(**json.load(f))
    return config, results


def summarize(config, results):
    # every runs final regret
    final_regret = results[:, :, :, -1]
    mean = final_regret.mean(axis=2)
    std = final_regret.std(axis=2, ddof=1)
    margin = 1.96 * std / np.sqrt(config.num_seeds)

    header = f"{'sigma':<10}"
    for agent_name in config.agents:
        header += f"{agent_name:<20}"
    print(header)

    for s, sigma in enumerate(config.env_sigmas):
        line = f"{sigma:<10}"
        for a, agent_name in enumerate(config.agents):
            cell = f"{mean[a,s]:.2f} ± {margin[a,s]:.2f}"
            line += cell.ljust(20)
        print(line)








