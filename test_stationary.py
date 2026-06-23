import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from subprocess import run

from kramersmoyal import km
import h5py

from utils import jeffreys_divergence


def generate(path, N_timesteps, dt, R, m, ep0, ep1):
    print("Starting data generation with Julia")
    run(f"julia generate.jl {path} {N_timesteps} {dt} {R} {m} {ep0} {ep1}".split())
    print("Finished data generation with Julia")


def do_split_km_h5(N_sets, path, dt, N_km=100, bw=None, flip_x=False):
    with h5py.File(path / "run.h5") as f:
        x = np.asarray(f["x"])
    N = len(x)
    n_per_subset = N // N_sets
    x_subsets = x[: n_per_subset * N_sets].reshape(N_sets, -1)
    max_min = np.max(np.min(x_subsets, axis=1))
    min_max = np.min(np.max(x_subsets, axis=1))
    if flip_x:
        bound = max(abs(max_min), abs(min_max))
        bins = np.linspace(-bound, bound, N_km + 1)
    else:
        bins = np.linspace(max_min, min_max, N_km + 1)
    centers = []
    pdfs = []
    mo1s = []
    mo2s = []
    for i in range(N_sets):
        x_subset = x[i * n_per_subset : (i + 1) * n_per_subset]
        if flip_x:
            x_subset = np.append(x_subset, -x_subset)
        (pdf, mo1, mo2), (center,) = km(x_subset, bins=bins, powers=2, bw=bw)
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
    np.savez(path / "kmcs.npz", centers=centers, pdfs=pdfs, mo1s=mo1s, mo2s=mo2s)


def analyse_and_plot(path):
    with np.load(path / "kmcs.npz") as f:
        centers = f["centers"]
        pdfs = f["pdfs"]
        mo1s = f["mo1s"]
        mo2s = f["mo2s"]

    fig_pdf, ax_pdf = plt.subplots()
    fig_mo1, ax_mo1 = plt.subplots()
    fig_mo2, ax_mo2 = plt.subplots()

    for center, pdf, mo1, mo2 in zip(centers, pdfs, mo1s, mo2s):
        ax_pdf.plot(center, pdf)
        ax_mo1.plot(center, mo1)
        ax_mo2.plot(center, mo2)
    ax_pdf.set_yscale("log")
    fig_path = path / "figs_stationary"
    fig_path.mkdir(511, True, True)
    fig_pdf.savefig(fig_path / "comp_pdfs.png")
    fig_mo1.savefig(fig_path / "comp_mo1s.png")
    fig_mo2.savefig(fig_path / "comp_mo2s.png")

    pdf0 = pdfs[0]
    for pdf in pdfs[1:]:
        jef_div = jeffreys_divergence(pdf0, pdf)
        print(jef_div)


def load_kms(path):
    with np.load(path / "kmcs.npz") as f:
        centers = f["centers"]
        pdfs = f["pdfs"]
        mo1s = f["mo1s"]
        mo2s = f["mo2s"]
    return centers, pdfs, mo1s, mo2s


HERE = Path.cwd().parent

model = HERE / "R0.016_m0.5_ep0m5_ep10.1/"
# kmc_9 = load_km(model)
generate(...)
do_km(2, model, 1e-3, 100, 2e-3, True)
do_split_km_h5(2, path, dt, N_km, bw, flip_x=True)

model = HERE / "R0.016_m0.5_ep0m5_ep10.1_8/"
# kmc_8 = load_km(model)
do_km(2, model, 1e-3, 100, 2e-3, True)

model = HERE / "R0.016_m0.5_ep0m5_ep10.1_7/"
# kmc_7 = load_km(model)
do_km(2, model, 1e-3, 100, 2e-3, True)

# fig_pdf, ax_pdf = plt.subplots()
# fig_mo1, ax_mo1 = plt.subplots()
# fig_mo2, ax_mo2 = plt.subplots()

# ax_pdf.plot(kmc_9[0], kmc_9[1], label="$10^9$")
# ax_mo1.plot(kmc_9[0], kmc_9[2], label="$10^9$")
# ax_mo2.plot(kmc_9[0], kmc_9[3], label="$10^9$")

# ax_pdf.plot(kmc_8[0], kmc_8[1], label="$10^8$")
# ax_mo1.plot(kmc_8[0], kmc_8[2], label="$10^8$")
# ax_mo2.plot(kmc_8[0], kmc_8[3], label="$10^8$")

# ax_pdf.plot(kmc_7[0], kmc_7[1], label="$10^7$")
# ax_mo1.plot(kmc_7[0], kmc_7[2], label="$10^7$")
# ax_mo2.plot(kmc_7[0], kmc_7[3], label="$10^7$")

# ax_pdf.set_xlabel("$x$")
# ax_pdf.set_ylabel("$P(x)$")
# ax_mo1.set_xlabel("$x$")
# ax_mo1.set_ylabel("$A(x)$")
# ax_mo2.set_xlabel("$x$")
# ax_mo2.set_ylabel("$C(x)$")

# ax_pdf.legend()
# ax_mo1.legend()
# ax_mo2.legend()

# ax_pdf.set_yscale("log")

# fig_path = HERE / "figs_stationary"
# fig_path.mkdir(511, True, True)
# fig_pdf.savefig(fig_path / "comp_pdfs.png")
# fig_mo1.savefig(fig_path / "comp_mo1s.png")
# fig_mo2.savefig(fig_path / "comp_mo2s.png")
