import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import gaussian_kde

import h5py


def do(path: Path, threshold: float | list[float], dt=1.0, sigma=1.0):
    with h5py.File(path / "run.h5") as f:
        x = np.abs(np.asarray(f["x"]))
    print("loaded x", flush=True)
    with h5py.File(path / "sizes.h5", "r+") as sizes:
        phi2 = x**2

        if isinstance(threshold, float):
            threshold = [threshold]
        assert isinstance(threshold, list)
        assert isinstance(threshold[0], float)

        # fig, ax = plt.subplots()
        # ax2 = ax.twinx()

        logphi = np.log(x[x != 0])
        log_min_thresh = np.log(min(threshold))
        logphi_range = np.linspace(
            max(np.min(logphi), log_min_thresh), np.max(logphi), 101
        )
        P_logphi = gaussian_kde(logphi[logphi > log_min_thresh])(logphi_range)
        phi4_range = np.exp(4 * logphi_range)
        P_phi4 = P_logphi / (4 * phi4_range)
        if "phi4_range" in sizes.keys():
            sizes[f"phi4_range"][...] = phi4_range
        else:
            sizes[f"phi4_range"] = phi4_range
        if "P_phi4" in sizes.keys():
            sizes[f"P_phi4"][...] = P_phi4
        else:
            sizes[f"P_phi4"] = P_phi4

        # ax.plot(phi4_range, P_phi4)
        for thresh in threshold:
            print(f"Thresh {thresh}", flush=True)
            q = x > thresh
            rising_edge = np.nonzero(q[1:] * (~q[:-1]))[0]
            falling_edge = np.nonzero((~q[1:]) * q[:-1])[0]

            size = np.zeros(min(len(rising_edge), len(falling_edge)))
            for i, (rise, fall) in enumerate(zip(rising_edge, falling_edge)):
                size[i] = np.sum(phi2[rise:fall]) * dt * sigma
            logsize = np.log(size)
            logsize_range = np.linspace(np.min(logsize), np.max(logsize), 101)

            P_logsize = gaussian_kde(logsize)(logsize_range)
            size_range = np.exp(logsize_range)
            P_size = P_logsize / size_range

            if f"{thresh}" in sizes.keys():
                sizes[f"{thresh}/size_range"][...] = size_range
                sizes[f"{thresh}/P_size"][...] = P_size
            else:
                sizes[f"{thresh}/size_range"] = size_range
                sizes[f"{thresh}/P_size"] = P_size
            # ax2.plot(size_range, P_size, "--")

        # fig.savefig(path / path.name / f"size_vs_phi4_{threshold}.png")


from numpy import correlate


def plot(path):
    print("plotting", flush=True)
    fig, ax = plt.subplots()
    # ax2 = ax.twinx()
    ax2 = ax
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xscale("log")
    with h5py.File(path / "sizes.h5") as f:
        phi4_range = np.asarray(f["phi4_range"])
        dphi4_range = phi4_range * (np.log(phi4_range[1]) - np.log(phi4_range[0]))
        P_phi4 = np.asarray(f["P_phi4"])
        P_phi4 /= np.sum(P_phi4 * dphi4_range)
        log_P_phi4 = np.log(P_phi4)
        ax.plot(phi4_range, P_phi4)
        for thresh in f.keys():
            if thresh.replace(".", "").replace("e", "").replace("-", "").isnumeric():
                thresh_val = float(thresh)
                size_range = np.asarray(f[f"{thresh}/size_range"])
                dlogsize_range = np.log(size_range[1]) - np.log(size_range[0])
                dsize_range = size_range * dlogsize_range
                P_size = np.asarray(f[f"{thresh}/P_size"])
                P_size /= np.sum(P_size * dsize_range)
                ax2.plot(size_range, P_size, "--", label=f"pre{thresh_val:.3e}")
                log_P_size = np.log(P_size)
                delay = (
                    len(log_P_phi4)
                    + len(log_P_size)
                    - 1
                    - np.argmax(correlate(log_P_phi4, log_P_size[::-1]))
                )
                size_range /= delay * dlogsize_range
                P_size /= np.sum(P_size * size_range * dlogsize_range)

                # ax2.plot(size_range, P_size, "--", label=f"post{thresh_val:.3e}")

    ax2.legend()

    fig.savefig(path / path.name / f"size_vs_phi4_{threshold}.png")


if __name__ == "__main__":
    from sys import argv

    path, threshold, dt, sigma = argv[1:]
    path = Path(path)
    if threshold.strip().startswith("["):
        threshold = [float(t) for t in threshold.strip()[1:-1].split(", ")]
    else:
        threshold = [float(threshold)]
    dt = float(dt)
    sigma = float(sigma)
    print(argv, flush=True)
    # do(path, threshold, dt, sigma)
    plot(path)
    print("FINISHED", flush=True)
