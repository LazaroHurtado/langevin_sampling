import numpy as np
from distributions.multi_variate_normal import MultiVariateNormal

class MixtureOfGaussians():
    def __init__(self, k: int = 2, **kwargs):
        self.dists = kwargs.get('dists', [MultiVariateNormal.random_distribution(d=2) for _ in range(k)])
        self.weights = kwargs.get('weights', [1/k for _ in range(k)])

    def sample(self, n: int):
        samples = []
        for _ in range(n):
            dist = np.random.choice(self.dists, p=self.weights)
            samples.append(dist.sample(1))
        return np.concatenate(samples, axis=0)

    def prob(self, x: np.ndarray):
        mixture = []
        for dist, weight in zip(self.dists, self.weights):
            p_x = dist.prob(x)
            mixture.append(p_x * weight)
        pdf = np.sum(mixture, axis=0)
        return pdf
        