import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from jitcsde import jitcsde, y
import symengine
import h5py

from kramersmoyal import km

from kmc_given_dx import km_given_dx


def generate(path: Path, dt, N_timesteps, R, m, ep0, ep1, seed=None):

    phi = y(0)

    f = [-R * phi + m * phi**3 - symengine.Abs(phi) * phi**3]
    g = [symengine.sqrt(ep0 + ep1 * phi**2)]

    SDE = jitcsde(f, g, n=1, additive=False)
    SDE.set_initial_value([0.0], 0)
    SDE.set_seed(seed)

    time = np.arange(0, N_timesteps, dtype=float) * dt
    x = np.fromiter(
        (SDE.integrate(t)[0] for t in time),  # type: ignore
        dtype=float,
        count=int(N_timesteps),
    )

    np.savez(path / "run.npz", time=time, x=x)
    del time, x


def generate_h5(path: Path, dt, N_timesteps, R, m, ep0, ep1, seed=None):

    phi = y(0)

    f = [-R * phi + m * phi**3 - symengine.Abs(phi) * phi**3]
    g = [symengine.sqrt(ep0 + ep1 * phi**2)]

    SDE = jitcsde(f, g, n=1, additive=False)
    SDE.set_initial_value([0.0], 0)
    SDE.set_seed(seed)

    time = np.arange(0, N_timesteps, dtype=float) * dt
    x = np.fromiter(
        (SDE.integrate(t)[0] for t in time),  # type: ignore
        dtype=float,
        count=int(N_timesteps),
    )

    with h5py.File(path / "run.h5") as f:
        f["time"] = time
        f["x"] = x
    del time, x


def do_km(path: Path, dt, N_km=100, bw=None, flip_x=False):
    with np.load(path / "run.npz") as f:
        x = f["x"]
    if flip_x:
        x = np.append(x, -x)
    (pdf, mo1, mo2), (centers,) = km(x, bins=N_km, powers=2, bw=bw)  # type: ignore
    del x
    dcenters = centers[1] - centers[0]
    pdf /= np.sum(pdf * dcenters)
    mo1 /= dt
    mo2 /= dt

    np.savez(path / "kmc.npz", centers=centers, pdf=pdf, mo1=mo1, mo2=mo2)


def do_km_h5(path: Path, dt, N_km=100, bw=None, flip_x=False):
    with h5py.File(path / "run.h5") as f:
        x = np.asarray(f["x"])
    if flip_x:
        x = np.append(x, -x)
    (pdf, mo1, mo2), (centers,) = km(x, bins=N_km, powers=2, bw=bw)  # type: ignore
    del x
    dcenters = centers[1] - centers[0]
    pdf /= np.sum(pdf * dcenters)
    mo1 /= dt
    mo2 /= dt

    np.savez(path / "kmc.npz", centers=centers, pdf=pdf, mo1=mo1, mo2=mo2)
    return centers, pdf, mo1, mo2


def do_km_h5_err(
    path: Path, dt, centers, bw=None, flip_x=False, M=15, N=10**8, rng=None
):
    if rng is None:
        rng = np.random.default_rng()
    dcenter = centers[1] - centers[0]
    bins = centers - dcenter / 2
    bins = np.append(bins, bins[-1] + dcenter)
    with h5py.File(path / "run.h5") as f:
        x = np.asarray(f["x"])
    dx = np.diff(x)
    x = x[:-1]
    if flip_x:
        x = np.append(x, -x)
        dx = np.append(dx, -dx)
    pdfs = []
    mo1s = []
    mo2s = []
    for _ in range(M):
        subset_mask = rng.choice(len(x), size=N)
        (pdf, mo1, mo2), (centers,) = km_given_dx(x[subset_mask], dx[subset_mask], bins=[bins], powers=2, bw=bw)  # type: ignore
        dcenters = centers[1] - centers[0]
        pdf /= np.sum(pdf * dcenters)
        mo1 /= dt
        mo2 /= dt
        pdfs.append(pdf)
        mo1s.append(mo1)
        mo2s.append(mo2)
    pdf_err = np.std(pdfs, axis=0)
    mo1_err = np.std(mo1s, axis=0)
    mo2_err = np.std(mo2s, axis=0)
    np.savez(
        path / "kmc_err.npz",
        centers=centers,
        pdf_err=pdf_err,
        mo1_err=mo1_err,
        mo2_err=mo2_err,
    )
    return centers, pdf_err, mo1_err, mo2_err


def bootstrapping(
    path: Path, dt: float, N_km=100, bw=None, flip_x=True, M=15, N=10**8, rng=None
):
    if rng is None:
        rng = np.random.default_rng()
    with h5py.File(path / "run.h5") as f:
        x = np.asarray(f["x"])
    dx = np.diff(x)
    x = x[:-1]
    if flip_x:
        x = np.append(x, -x)
        dx = np.append(dx, -dx)
    bins = np.linspace(np.min(x), np.max(x), N_km + 1)
    centers = (bins[1:] + bins[:-1]) / 2
    dcenters = centers[1] - centers[0]
    pdfs = []
    mo1s = []
    mo2s = []
    print("Starting bootstrap...")
    for i in range(M):
        print(i, "/", M, flush=True)
        subset_mask = rng.choice(len(x), size=N)
        (pdf, mo1, mo2), _ = km_given_dx(x[subset_mask], dx[subset_mask], bins=[bins], powers=2, bw=bw)  # type: ignore
        pdf /= np.sum(pdf * dcenters)
        pdf[pdf < 1e-10] = 1e-10
        pdf /= np.sum(pdf * dcenters)
        mo1 /= dt
        mo2 /= dt
        pdfs.append(pdf)
        mo1s.append(mo1)
        mo2s.append(mo2)
        del subset_mask
    pdf_mean = np.mean(np.log(pdfs), axis=0)
    mo1_mean = np.mean(mo1s, axis=0)
    mo2_mean = np.mean(mo2s, axis=0)
    pdf_err = np.std(np.log(pdfs), axis=0)
    mo1_err = np.std(mo1s, axis=0)
    mo2_err = np.std(mo2s, axis=0)
    with h5py.File(path / "kmc_bootstrap.h5", "w") as f:
        f["centers"] = centers
        f["pdf_mean"] = pdf_mean
        f["mo1_mean"] = mo1_mean
        f["mo2_mean"] = mo2_mean
        f["pdf_err"] = pdf_err
        f["mo1_err"] = mo1_err
        f["mo2_err"] = mo2_err
        f["pdfs"] = pdfs
        f["mo1s"] = mo1s
        f["mo2s"] = mo2s
    print(f'Saved {path / "kmc_bootstrap.h5"}')


def do_run_plot_h5(path, dt, skip=1000):
    with h5py.File(path / "run.h5") as f:
        x = np.asarray(f["x"])[::skip]
    t = np.arange(len(x)) * dt * skip
    plt.rcParams["font.size"] = 15
    fig, ax = plt.subplots()
    ax.plot(t, x)
    ax.set_xlabel("$t$")
    ax.set_ylabel("$x$")
    fig.tight_layout()
    (path / path.name).mkdir(511, True, True)
    fig.savefig(path / path.name / f"run_{skip}.png")


def load_km(path: Path):
    with np.load(path / "kmc.npz") as f:
        centers = f["centers"]
        pdf = f["pdf"]
        mo1 = f["mo1"]
        mo2 = f["mo2"]
    return centers, pdf, mo1, mo2


def load_km_err(path: Path):
    with np.load(path / "kmc_err.npz") as f:
        pdf_err = f["pdf_err"]
        mo1_err = f["mo1_err"]
        mo2_err = f["mo2_err"]
    return pdf_err, mo1_err, mo2_err


def load_bootstrap(path: Path):
    with h5py.File(path / "kmc_bootstrap.h5") as f:
        centers = np.asarray(f["centers"])
        pdf_mean = np.asarray(f["pdf_mean"])
        mo1_mean = np.asarray(f["mo1_mean"])
        mo2_mean = np.asarray(f["mo2_mean"])
        pdf_err = np.asarray(f["pdf_err"])
        mo1_err = np.asarray(f["mo1_err"])
        mo2_err = np.asarray(f["mo2_err"])
        pdfs = np.asarray(f["pdfs"])
        mo1s = np.asarray(f["mo1s"])
        mo2s = np.asarray(f["mo2s"])
    return (
        centers,
        pdf_mean,
        mo1_mean,
        mo2_mean,
        pdf_err,
        mo1_err,
        mo2_err,
        pdfs,
        mo1s,
        mo2s,
    )
