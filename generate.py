import numpy as np

from jitcsde import jitcsde, y
import symengine

from kramersmoyal import km

from pathlib import Path

runs = Path(__file__).parent / "runs"
runs.mkdir(parents=True, exist_ok=True)
# print(runs)
# R = 0.016
# m = 0.7
# ep0 = 1e-5
# ep1 = 0.1
# dt = 1e-3
# N = 1e7


def generate(path, dt, N_timesteps, R, m, ep0, ep1, seed=None):

    phi = y(0)

    f = [-R * phi + m * phi**3 - symengine.Abs(phi) * phi**3]
    g = [symengine.sqrt(ep0 + ep1 * phi**2)]

    SDE = jitcsde(f, g, n=1, additive=False)
    SDE.set_initial_value([0.0], 0)
    SDE.set_seed(seed)

    time = np.arange(0, N_timesteps, dtype=float) * dt
    x = np.fromiter(
        (SDE.integrate(t)[0] for t in time), dtype=float, count=int(N_timesteps)
    )

    np.savez(path / "run.npz", time=time, x=x)
    del time, x
    # do_km(path, dt, bw=bw)


def do_km(path, dt, N_km=100, bw=None, flip_x=False):
    with np.load(path / "run.npz") as f:
        x = f["x"]
    if flip_x:
        x = np.append(x, -x)
    (pdf, mo1, mo2), (centers,) = km(x, bins=N_km, powers=2, bw=bw)
    del x
    dcenters = centers[1] - centers[0]
    pdf /= np.sum(pdf * dcenters)
    mo1 /= dt
    mo2 /= dt

    np.savez(path / "kmc.npz", centers=centers, pdf=pdf, mo1=mo1, mo2=mo2)


import h5py


def do_km_h5(path, dt, N_km=100, bw=None, flip_x=False):
    with h5py.File(path / "run.h5") as f:
        x = np.asarray(f["x"])
    if flip_x:
        x = np.append(x, -x)
    (pdf, mo1, mo2), (centers,) = km(x, bins=N_km, powers=2, bw=bw)
    del x
    dcenters = centers[1] - centers[0]
    pdf /= np.sum(pdf * dcenters)
    mo1 /= dt
    mo2 /= dt

    np.savez(path / "kmc.npz", centers=centers, pdf=pdf, mo1=mo1, mo2=mo2)


def load_km(path):
    with np.load(path / "kmc.npz") as f:
        centers = f["centers"]
        pdf = f["pdf"]
        mo1 = f["mo1"]
        mo2 = f["mo2"]
    return centers, pdf, mo1, mo2


generate(Path("/net/home/zach/") / "test", 0.1, int(1e8), 0.016, 1.1, 1e-5, 0.1)
do_km(Path("/net/home/zach/") / "test", 0.1, 100, 2e-3)
c, p, m1, m2 = load_km(Path("/net/home/zach/") / "test")

import matplotlib.pyplot as plt

fig, axes = plt.subplots(3)
axes[0].plot(c, p)
axes[1].plot(c, m1)
axes[2].plot(c, m2)
fig.savefig(Path("/net/home/zach/") / "test/test.png")
