import numpy as np
import matplotlib.pyplot as plt
from kramersmoyal import km

from pathlib import Path

import h5py


def do_km(N_sets, path, dt, N_km=100, bw=None, flip_x=False):
    with h5py.File(path / "run.h5") as f:
        x = np.asarray(f["x"])
    N = len(x)
    n_per_subset = N // N_sets
    centers = []
    pdfs = []
    mo1s = []
    mo2s = []
    for i in range(N_sets):
        x_subset = x[i * n_per_subset : (i + 1) * n_per_subset]
        if flip_x:
            x_subset = np.append(x_subset, -x_subset)
        (pdf, mo1, mo2), (center,) = km(x_subset, bins=N_km, powers=2, bw=bw)
        del x_subset
        dcenters = center[1] - center[0]
        pdf /= np.sum(pdf * dcenters)
        mo1 /= dt
        mo2 /= dt

        centers.append(center)
        pdfs.append(pdf)
        mo1s.append(mo1)
        mo2s.append(mo2)
    del x

    fig_pdf, ax_pdf = plt.subplots()
    fig_mo1, ax_mo1 = plt.subplots()
    fig_mo2, ax_mo2 = plt.subplots()

    for centers, pdf, mo1, mo2 in zip(centers, pdfs, mo1s, mo2s):
        ax_pdf.plot(centers, pdf)
        ax_mo1.plot(centers, mo1)
        ax_mo2.plot(centers, mo2)
    ax_pdf.set_yscale("log")
    fig_path = path / "figs_stationary"
    fig_path.mkdir(511, True, True)
    fig_pdf.savefig(fig_path / "comp_pdfs.png")
    fig_mo1.savefig(fig_path / "comp_mo1s.png")
    fig_mo2.savefig(fig_path / "comp_mo2s.png")

    # np.savez(path / "kmc.npz", centers=centers, pdf=pdf, mo1=mo1, mo2=mo2)


HERE = Path.cwd().parent

model = HERE / "R0.016_m0.5_ep0m5_ep10.1/"
do_km(2, model, 1e-3, 100, 2e-3, True)

model = HERE / "R0.016_m0.5_ep0m5_ep10.1_8/"
do_km(2, model, 1e-3, 100, 2e-3, True)

model = HERE / "R0.016_m0.5_ep0m5_ep10.1_7/"
do_km(2, model, 1e-3, 100, 2e-3, True)
