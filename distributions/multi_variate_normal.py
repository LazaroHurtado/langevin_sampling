import numpy as np

class MultiVariateNormal():
    def __init__(self,
                 mean: np.ndarray = 0,
                 covariance: np.ndarray = 1,
                 noise: np.ndarray = 0.0,
                 d: int = 2):
        self.mean = mean
        self.covariance = covariance + (np.eye(d) * noise)
        self.noise = noise
        self.d = d

    def random_distribution(d: int = 2):
        mean = np.random.uniform(-8, 8, size=d)
        covariance = np.random.uniform(0.25, 2, size=d)
        noise = np.random.uniform(0, 1, size=d)
        return MultiVariateNormal(np.array(mean), np.diag(covariance), noise, d)

    def sample(self, n: int = 1):
        return np.random.multivariate_normal(self.mean, self.covariance, n)

    def prob(self, x: np.ndarray):
        partition = 1 / np.sqrt((2 * np.pi) ** self.d * np.linalg.det(self.covariance))
        exponent = -0.5 * np.sum((x - self.mean) @ np.linalg.inv(self.covariance) * (x - self.mean), axis=1)
        return partition * np.exp(exponent)