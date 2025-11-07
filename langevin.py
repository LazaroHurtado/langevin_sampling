import numpy as np

from distributions.kernel_density_estimation import KernelDensityEstimation

class LangevinDynamics():

    def __init__(self, kde: KernelDensityEstimation, epsilon: float = 1e-2):
        self.kde = kde
        self.dp_dx, self.dp_dy = kde.log_prob_gradient()
        self.epsilon = epsilon

    def simulate(self, n_steps: int = 100, x = None):
        if x is None:
            x, spacing = self.kde.mesh_loc(np.random.uniform(-10, 10, size=2))
        else:
            _, spacing = self.kde.mesh_loc(x)
        start = x.copy()

        for _ in range(n_steps):
            dx = self.dp_dx[spacing[1], spacing[0]]
            dy = self.dp_dy[spacing[1], spacing[0]]

            scaled_noise = np.sqrt(2 * self.epsilon) * np.random.normal(0, 1, size=2)
            
            x += self.epsilon * np.array([dx, dy]) + scaled_noise
            
            _, spacing = self.kde.mesh_loc(x)
        
        return start, x
