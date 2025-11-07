import numpy as np
from tqdm import tqdm

class MarkovChainMonteCarlo:
    def __init__(self, sampling_method):
        self.sampling_method = sampling_method

    def simulate(self, n_steps: int = 100, sampling_steps: int = 100, ax=None):
        x = None
        collected = []

        for _ in tqdm(range(n_steps)):
            _, x = self.sampling_method.simulate(x=x, n_steps=sampling_steps)
            if ax is not None:
                collected.append(x.copy())
        
        if ax is not None and collected:
            pts = np.vstack(collected)
            xlim = self.sampling_method.kde.xlim
            ylim = self.sampling_method.kde.ylim
            
            H, xedges, yedges = np.histogram2d(
                pts[:, 0], pts[:, 1],
                bins=50,
                range=[[xlim[0], xlim[1]], [ylim[0], ylim[1]]]
            )
            
            ax.imshow(
                H.T,
                extent=[xlim[0], xlim[1], ylim[0], ylim[1]],
                origin='lower',
                alpha=0.6,
            )

        return ax