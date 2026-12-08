import json
from dataclasses import dataclass, asdict
from agents import RandomAgent, GaussianTS, NIGTS, SharedNIGTS
from ad import ADAgent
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
    seed_start: int = 0


def make_agent(name, k, rng, env_sigma, models=None):
    if name == "random":
        return RandomAgent(k, rng)
    elif name == "oracle":
        return GaussianTS(k, env_sigma, rng=rng)
    elif name == "nig":
        return NIGTS(k, rng)
    elif name == "shared_nig":
        return SharedNIGTS(k, rng)
    elif name.startswith("fixed_"):
        noise = float(name.split("fixed_")[1])
        return GaussianTS(k, noise, rng=rng, )
    elif name.startswith("ad"):
        return ADAgent(k, rng, models[name])
    else:
        raise ValueError(f"Unknown agent: {name}")


def run_experiment(config, models=None):
    results = np.zeros((len(config.agents), len(config.env_sigmas), config.num_seeds, config.steps))
    for a, agent_name in enumerate(config.agents):
        for s, env_sigma in enumerate(config.env_sigmas):
            print(f"Running experiment for {agent_name} with sigma {env_sigma}")
            for seed in range(config.num_seeds):
                task_seed = config.seed_start + seed
                env_rng = np.random.default_rng([task_seed, 0])
                agent_rng = np.random.default_rng([task_seed, 1])
                bandit = GaussianBandit(config.k, env_sigma, env_rng)
                agent = make_agent(agent_name, config.k, agent_rng, env_sigma, models)
                history = run_episode(agent, bandit, config.steps)
                results[a, s, seed] = history
    return results


def save_results(config, results):
    os.makedirs(f"results/{config.name}", exist_ok=True)
    np.savez(f"results/{config.name}/regrets.npz", regrets=results)

    with open(f'results/{config.name}/config.json', 'w') as f:
        json.dump(asdict(config), f, indent=2)

def load_results(name):
    data = np.load(f"results/{name}/regrets.npz")
    results = data["regrets"]
    with open(f'results/{name}/config.json', 'r') as f:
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



def paired_comparison(config, results, agent1, agent2):
    agent1_idx = config.agents.index(agent1)
    agent2_idx = config.agents.index(agent2)
    difference = results[agent1_idx, :, :, -1] - results[agent2_idx, :, :, -1]
    mean = difference.mean(axis=1)
    std = difference.std(axis=1, ddof=1)
    margin = 1.96 * std / np.sqrt(config.num_seeds)

    print(f"Paired Comparison of: {agent1} − {agent2}")
    print(f"{'sigma':<10}{'difference':<20}verdict")
    for i, env_sigma in enumerate(config.env_sigmas):
        lower = mean[i] - margin[i]
        upper = mean[i] + margin[i]

        if lower > 0:
            verdict = f"{agent2} is better"
        elif upper < 0:
            verdict = f"{agent1} is better"
        else:
            verdict = "no clear difference"

        line = f"{env_sigma:<10}"
        cell = f"{mean[i]:.2f} ± {margin[i]:.2f}"
        line += cell.ljust(20)
        line += verdict
        print(line)
