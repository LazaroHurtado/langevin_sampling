import numpy as np

from distributions.multi_variate_normal import MultiVariateNormal
from distributions.mixture_of_gaussians import MixtureOfGaussians

class KernelDensityEstimation():
    def __init__(self,
                 dist,
                 xlim: tuple = (-10, 10),
                 ylim: tuple = (-10, 10),
                 xres: int = 100,
                 yres: int = 100):
        self.dist = dist

        self.xlim = xlim
        self.ylim = ylim
        self.shape = (yres, xres)

        self.x = np.linspace(xlim[0], xlim[1], xres)
        self.y = np.linspace(ylim[0], ylim[1], yres)
        self.mesh = np.meshgrid(self.x, self.y)

    def pdf(self):
        x, y = self.mesh
        xy = np.c_[x.ravel(), y.ravel()]

        z = self.dist.prob(xy)
        z = np.clip(z, 1e-10, None)  # Prevent extremely small values
        return z.reshape(self.shape)

    def prob_gradient(self):
        p = self.pdf()
        dp_dy, dp_dx = np.gradient(p)
        return dp_dx, dp_dy

    def log_prob_gradient(self):
        p = self.pdf()
        log_p = np.log(p + 1e-8)
        dp_dy, dp_dx = np.gradient(log_p)
        return dp_dx, dp_dy

    def plot_mean(self, ax, **kwargs):
        dists = []
        if isinstance(self.dist, MixtureOfGaussians):
            dists = self.dist.dists
        elif isinstance(self.dist, MultiVariateNormal):
            dists = [self.dist]

        for dist in dists:
            ax.scatter(*dist.mean, **kwargs)
        return ax

    def plot_dist(self, ax, **kwargs):
        p = self.pdf()

        ax.set_xlim(self.xlim)
        ax.set_ylim(self.ylim)

        ax.imshow(p, extent=(self.xlim[0], self.xlim[1], self.ylim[0], self.ylim[1]), origin='lower')
        self.plot_mean(ax, **kwargs)

        return ax
    
    def plot_log_prod_gradient(self, ax, step: int = 1, **kwargs):
        x, y = self.mesh
        dp_dx, dp_dy = self.log_prob_gradient()

        ax.quiver(x[::step, ::step], y[::step, ::step],
                  dp_dx[::step, ::step], dp_dy[::step, ::step],
                  color="white", **kwargs)
        
        return ax
    
    def mesh_loc(self, x):
        yres, xres = self.shape

        x1 = x[0]
        x1_spacing = (self.xlim[1] - self.xlim[0]) / (xres - 1)
        x1_spaced_by = round((x1 - self.xlim[0]) / x1_spacing)
        x1_spaced_by = max(0, min(x1_spaced_by, xres - 1))
        closest_x = self.xlim[0] + x1_spaced_by * x1_spacing

        x2 = x[1]
        x2_spacing = (self.ylim[1] - self.ylim[0]) / (yres - 1)
        x2_spaced_by = round((x2 - self.ylim[0]) / x2_spacing)
        x2_spaced_by = max(0, min(x2_spaced_by, yres - 1))
        closest_y = self.ylim[0] + x2_spaced_by * x2_spacing

        return np.array([closest_x, closest_y]), np.array([x1_spaced_by, x2_spaced_by])
