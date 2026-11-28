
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

