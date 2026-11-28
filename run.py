import numpy as np


def run_episode(agent, bandit, num_steps):
    """Run one agent on one bandit for num_steps steps. Returns the cumulative regret after each step."""
    history = []
    running_regret_total = 0
    for _ in range(num_steps):
        action = agent.select_action()
        reward = bandit.pull(action)
        agent.update(action, reward)
        regret = bandit.best_mean() - bandit.means[action]
        running_regret_total += regret
        history.append(running_regret_total)
    return history


def record_episode(agent, bandit, num_steps):
    """returns actions, rewards for each step"""
    actions = np.zeros(num_steps, dtype=int)
    rewards = np.zeros(num_steps)
    for t in range(num_steps):
        action = agent.select_action()
        reward = bandit.pull(action)
        actions[t] = action
        rewards[t] = reward
        agent.update(action, reward)
    return actions, rewards
