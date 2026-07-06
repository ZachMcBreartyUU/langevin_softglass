import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from subprocess import run

from kramersmoyal import km
import h5py

from utils import jeffreys_divergence, SteadyFP


def generate(path, N_timesteps, dt, R, m, ep0, ep1):
    print("Starting data generation with Julia")
    run(f"julia generate.jl {path} {N_timesteps} {dt} {R} {m} {ep0} {ep1}".split())
    print("Finished data generation with Julia")


def do_split_km_h5(N_sets, path, dt, N_km=100, bw=None, flip_x=False):
    print(f"Loading dataset at {path}")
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

        (pdf, mo1, mo2), (center,) = km(x_subset, bins=(bins,), powers=2, bw=bw)  # type: ignore # Kramers-Moyal is poorly typed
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
    print("Saving kmcs")
    np.savez(path / "kmcs.npz", centers=centers, pdfs=pdfs, mo1s=mo1s, mo2s=mo2s)


def analyse_and_plot(path, R, m, ep0, ep1):
    print("Loading kmcs")
    with np.load(path / "kmcs.npz") as f:
        centers = f["centers"]
        pdfs = f["pdfs"]
        mo1s = f["mo1s"]
        mo2s = f["mo2s"]
    c0 = centers[0]
    sfp = SteadyFP(len(centers[0]), centers[0][1] - centers[0][0])
    mo1_true = -R * c0 + m * c0**3 - c0**3 * np.abs(c0)
    mo2_true = (ep0 + ep1 * c0**2) / 2
    pdf_true = sfp.solve(mo1_true, mo2_true)
    pdf_true /= np.sum(pdf_true * (c0[1] - c0[0]))

    fig_pdf, ax_pdf = plt.subplots()
    fig_mo1, ax_mo1 = plt.subplots()
    fig_mo2, ax_mo2 = plt.subplots()

    ax_pdf.plot(c0, pdf_true, label="True")
    ax_mo1.plot(c0, mo1_true, label="True")
    ax_mo2.plot(c0, mo2_true, label="True")

    for i, center, pdf, mo1, mo2 in zip(range(len(centers)), centers, pdfs, mo1s, mo2s):
        ax_pdf.plot(center, pdf, label=i)
        ax_mo1.plot(center, mo1, label=i)
        ax_mo2.plot(center, mo2, label=i)
    ax_pdf.set_yscale("log")
    ax_pdf.legend()
    ax_mo1.legend()
    ax_mo2.legend()
    fig_path = path / "figs_stationary"
    fig_path.mkdir(511, True, True)
    print(f"Saving kmcs plots at {fig_path}")
    fig_pdf.savefig(fig_path / "comp_pdfs.png")
    fig_mo1.savefig(fig_path / "comp_mo1s.png")
    fig_mo2.savefig(fig_path / "comp_mo2s.png")

    pdf0 = pdf_true
    print("Jef div w.r.t. true pdf")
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


if __name__ == "__main__":
    HERE = Path.cwd().parent
    model = HERE / "example_run/"
    model.mkdir(511, True, True)

    generate(model, 1e7, 1e-3, 0.016, 1.1, 1e-5, 0.1)
    do_split_km_h5(2, model, 1e-3, 101, 2e-3, flip_x=True)
    analyse_and_plot(model, 0.016, 1.1, 1e-5, 0.1)
