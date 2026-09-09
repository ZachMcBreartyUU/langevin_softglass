import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import gaussian_kde

import h5py

from utils import jeffreys_divergence, SteadyFP


def do(path: Path, threshold: float | list[float], dt=1.0, sigma=1.0):
    with h5py.File(path / "run.h5") as f:
        x = np.abs(f["x"])

    if isinstance(threshold, float):
        threshold = [threshold]
    assert isinstance(threshold, list)
    assert isinstance(threshold[0], float)

    for thresh in threshold:
        x_range = np.linspace(np.min(x[x > thresh]), np.max(x), 101)
        phi2 = x**2
        phi4 = phi2**2
        P_phi4 = gaussian_kde(phi4)(x_range**4)

        q = x > thresh
        rising_edge = np.nonzero(q[1:] == 1 and q[:-1] == 0)
        falling_edge = np.nonzero(q[1:] == 0 and q[:-1] == 1)

        size = np.zeros(min(len(rising_edge), len(falling_edge)))
        for i, (rise, fall) in enumerate(zip(rising_edge, falling_edge)):
            size[i] = np.sum(phi2[rise:fall]) * dt * sigma
        size_range = np.linspace(np.min(size), np.max(size), 101)

        P_size = gaussian_kde(size)(size_range)

        fig, ax = plt.subplots()

        ax.plot(x_range**4, P_phi4)
        ax2 = ax.twinx()

        ax2.plot(size_range, P_size)

        fig.savefig(path / "figs" / f"size_vs_phi4_{thresh}.png")


if __name__ == "__main__":
    from sys import argv

    path, threshold, dt, sigma = argv[1:]
    path = Path(path)
    if threshold.strip().startswith("["):
        threshold = [float(t) for t in threshold[1:-1].split(", ")]
    else:
        threshold = [float(threshold)]
    dt = float(dt)
    sigma = float(sigma)

    do(path, threshold, dt, sigma)
