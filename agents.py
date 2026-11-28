import numpy as np

class RandomAgent:
    """ Agent selects actions randomly """
    def __init__(self, k, rng):
        self.k = k
        self.rng = rng

    def select_action(self):
        return self.rng.integers(0, self.k)

    def update(self, action, reward):
        pass



class GaussianTS:
    """ GaussianTS the agent uses the assumed set sigma to select actions cannot change """
    def __init__(self, k, assumed_sigma, rng):
        self.k = k
        self.sigma = assumed_sigma
        self.rng = rng
        self.pull_count = np.zeros(k)
        self.reward_sum = np.zeros(k)

    def update(self, action, reward):
        self.reward_sum[action] += reward
        self.pull_count[action] += 1



    def select_action(self):
        """
       Precision = 1 + N / σ²          -> N = number of pulls
       Centre = (R / σ²) / Precision   -> R = sum of the rewards
       STD = 1 / √Precision
       """
        precision = 1 + self.pull_count / self.sigma**2
        centre = (self.reward_sum / self.sigma**2) / precision
        std = 1 / np.sqrt(precision)
        samples = self.rng.normal(centre, std)
        return np.argmax(samples)


class NIGTS:
    def __init__(self, k, rng, mu0=0.0, lambda0=0.01, alpha0=1.0, beta0=0.2):
        self.k = k
        self.rng = rng
        self.mu0 = mu0
        self.lambda0 = lambda0
        self.alpha0 = alpha0
        self.beta0 = beta0

        self.pull_count = np.zeros(k)
        self.reward_sum = np.zeros(k)
        self.reward_sq_sum = np.zeros(k)

    def update(self, action, reward):
        self.reward_sum[action] += reward
        self.pull_count[action] += 1
        self.reward_sq_sum[action] += reward**2

    def select_action(self):
        """
        λ = λ₀ + n                                      (how much evidence it has about the mean, counted in pulls. Starts with a small value and goes up by 1 each pull)
        μ = (λ₀ μ₀ + sum) / λ                           (Best guess of the mean, "center".)
        α = α₀ + n/2                                    (How much evidence it has about the noise, it goes up by 1/2 every pull)
        β = β₀ + ½ × (sum_sq + λ₀ μ₀² − λ μ²)           (Running total of how much the rewards have disagreed with each other. calm rewards add very little, jumpy rewards add a lot.)
        """
        lam = self.lambda0 + self.pull_count
        mu = (self.lambda0 * self.mu0 + self.reward_sum) / lam
        alpha = self.alpha0 + self.pull_count / 2
        beta = self.beta0 + (self.reward_sq_sum + self.lambda0 * self.mu0**2 - lam*mu**2) / 2

        precision_sample = self.rng.gamma(alpha, 1/beta)
        variance = 1 / precision_sample
        std = np.sqrt(variance / lam)
        mean_samples = self.rng.normal(mu, std)
        return np.argmax(mean_samples)


class SharedNIGTS(NIGTS):
    def select_action(self):
        """
        λ = λ₀ + n                                              (how much evidence it has about the mean, counted in pulls. Starts with a small value and goes up by 1 each pull)
        μ = (λ₀ μ₀ + sum) / λ                                   (Best guess of the mean, "center".)
        α = α₀ + (total pulls across all arms)/2                (one shared noise belief for the whole task)
        β = β₀ + Σ over arms of ½ × (sum_sq + λ₀ μ₀² − λ μ²)    (each arm's disagreement around its own mean, added up)            """
        lam = self.lambda0 + self.pull_count
        mu = (self.lambda0 * self.mu0 + self.reward_sum) / lam
        alpha = self.alpha0 + np.sum(self.pull_count) / 2
        arm_disagreement = (self.reward_sq_sum + self.lambda0 * self.mu0 ** 2 - lam * mu ** 2) / 2
        beta = self.beta0 + np.sum(arm_disagreement)

        precision_sample = self.rng.gamma(alpha, 1 / beta)
        variance = 1 / precision_sample
        std = np.sqrt(variance / lam)
        mean_samples = self.rng.normal(mu, std)
        return np.argmax(mean_samples)