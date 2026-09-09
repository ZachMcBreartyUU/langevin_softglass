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


def do_split_km_h5_2D(N_sets, path, dt, N_km=(25, 25), bw=None, flip_p=False):
    print(f"Loading dataset at {path}")
    with h5py.File(path / "run.h5") as f:
        p = np.asarray(f["phi"])
        s = np.asarray(f["sigma"])
    N = len(p)
    n_per_subset = N // N_sets
    p_subsets = p[: n_per_subset * N_sets].reshape(N_sets, -1)
    s_subsets = s[: n_per_subset * N_sets].reshape(N_sets, -1)
    del p, s
    max_min_p = np.max(np.min(p_subsets, axis=1))
    min_max_p = np.min(np.max(p_subsets, axis=1))
    max_min_s = np.max(np.min(s_subsets, axis=1))
    min_max_s = np.min(np.max(s_subsets, axis=1))

    if flip_p:
        bound = max(abs(max_min_p), abs(min_max_p))
        bins_p = np.linspace(-bound, bound, N_km[0] + 1)
    else:
        bins_p = np.linspace(max_min_p, min_max_p, N_km[0] + 1)
    bins_s = np.linspace(-max_min_s, min_max_s, N_km[1] + 1)
    centers_p = []
    centers_s = []
    pdfs = []
    mo10s = []
    mo20s = []
    mo01s = []
    mo02s = []
    for i in range(N_sets):
        p_subset = p_subsets[i]
        s_subset = s_subsets[i]
        if flip_p:
            p_subset = np.append(p_subset, -p_subset)
            s_subset = np.append(s_subset, s_subset)

        powers = np.array(
            [[0, 0], [1, 0], [2, 0], [0, 1], [0, 2]]
        )  # ignore cross moments
        (pdf, mo10, mo20, mo01, mo02), (center_p, center_s) = km(np.stack([p_subset, s_subset], axis=-1), bins=(bins_p, bins_s), powers=powers, bw=bw)  # type: ignore # Kramers-Moyal is poorly typed
        del p_subset, s_subset
        dcenters_p = center_p[1] - center_p[0]
        dcenters_s = center_s[1] - center_s[0]
        pdf /= np.sum(pdf * dcenters_p * dcenters_s)
        mo10 /= dt
        mo20 /= dt
        mo01 /= dt
        mo02 /= dt

        centers_p.append(center_p)
        centers_s.append(center_s)
        pdfs.append(pdf)
        mo10s.append(mo10)
        mo20s.append(mo20)
        mo01s.append(mo01)
        mo02s.append(mo02)
    del p_subsets, s_subsets
    print("Saving kmcs")
    np.savez(
        path / "kmcs_2D.npz",
        centers_p=centers_p,
        centers_s=centers_s,
        pdfs=pdfs,
        mo10s=mo10s,
        mo20s=mo20s,
        mo01s=mo01s,
        mo02s=mo02s,
    )


def analyse_and_plot_2D(path, R, ep0, ep1, tau, lb, U):
    print("Loading kmcs")
    with np.load(path / "kmcs_2D.npz") as f:
        centers_p = f["centers_p"]
        centers_s = f["centers_s"]
        pdfs = f["pdfs"]
        mo10s = f["mo10s"]
        mo20s = f["mo20s"]
        mo01s = f["mo01s"]
        mo02s = f["mo02s"]

    mask = pdfs < 1e-7
    pdfs[mask] = None
    mo10s[mask] = None
    mo20s[mask] = None
    mo01s[mask] = None
    mo02s[mask] = None
    cp0 = centers_p[0]
    cs0 = centers_s[0]
    phi_mesh, sigma_mesh = np.meshgrid(cp0, cs0, indexing="ij")
    sfp = SteadyFP([len(cp0), len(cs0)], (cp0[1] - cp0[0], cs0[1] - cs0[0]))
    m_mesh = np.zeros_like(sigma_mesh)
    m_mesh[sigma_mesh > 1] = (sigma_mesh[sigma_mesh > 1] - 1) / np.sqrt(
        sigma_mesh[sigma_mesh > 1]
    )
    mo10_true = -R * phi_mesh + m_mesh * phi_mesh**3 - phi_mesh**3 * np.abs(phi_mesh)
    mo20_true = (ep0 + ep1 * phi_mesh**2) / 2
    mo01_true = (
        U - phi_mesh**2 * sigma_mesh - lb * (m_mesh**2 - phi_mesh**2) * sigma_mesh
    ) / tau
    mo02_true = np.zeros_like(phi_mesh)
    pdf_true = sfp.solve([mo10_true, mo01_true], [mo20_true, mo02_true])
    dpds = (cp0[1] - cp0[0]) * (cs0[1] - cs0[0])
    pdf_true /= np.sum(pdf_true * dpds)

    # mask = pdf_true < 1e-7
    # pdf_true[mask] = None
    # mo10_true[mask] = None
    # mo20_true[mask] = None
    # mo01_true[mask] = None
    # mo02_true[mask] = None

    fig_pdf, ax_pdf = plt.subplots(subplot_kw={"projection": "3d"})  # type: ignore
    fig_mo10, ax_mo10 = plt.subplots(subplot_kw={"projection": "3d"})  # type: ignore
    fig_mo20, ax_mo20 = plt.subplots(subplot_kw={"projection": "3d"})  # type: ignore
    fig_mo01, ax_mo01 = plt.subplots(subplot_kw={"projection": "3d"})  # type: ignore
    fig_mo02, ax_mo02 = plt.subplots(subplot_kw={"projection": "3d"})  # type: ignore
    from mpl_toolkits.mplot3d import Axes3D
    from matplotlib import colormaps

    ax_pdf: Axes3D
    ax_mo10: Axes3D
    ax_mo20: Axes3D
    ax_mo01: Axes3D
    ax_mo02: Axes3D
    colours = colormaps.get_cmap("tab10")(np.linspace(0, 1, len(pdfs) + 1))

    # for i, (pdf, mo10, mo20, mo01, mo02) in enumerate(
    #     zip(pdfs, mo10s, mo20s, mo01s, mo02s)
    # ):
    #     ax_pdf.plot_wireframe(
    #         phi_mesh, sigma_mesh, pdf, label=i, color=colours[i + 1], axlim_clip=True
    #     )
    #     ax_mo10.plot_wireframe(
    #         phi_mesh, sigma_mesh, mo10, label=i, color=colours[i + 1], axlim_clip=True
    #     )
    #     ax_mo20.plot_wireframe(
    #         phi_mesh, sigma_mesh, mo20, label=i, color=colours[i + 1], axlim_clip=True
    #     )
    #     ax_mo01.plot_wireframe(
    #         phi_mesh, sigma_mesh, mo01, label=i, color=colours[i + 1], axlim_clip=True
    #     )
    #     ax_mo02.plot_wireframe(
    #         phi_mesh, sigma_mesh, mo02, label=i, color=colours[i + 1], axlim_clip=True
    #     )
    ax_pdf.plot_wireframe(
        phi_mesh, sigma_mesh, pdf_true, label="True", color=colours[0], axlim_clip=True
    )
    ax_mo10.plot_wireframe(
        phi_mesh, sigma_mesh, mo10_true, label="True", color=colours[0], axlim_clip=True
    )
    ax_mo20.plot_wireframe(
        phi_mesh, sigma_mesh, mo20_true, label="True", color=colours[0], axlim_clip=True
    )
    ax_mo01.plot_wireframe(
        phi_mesh, sigma_mesh, mo01_true, label="True", color=colours[0], axlim_clip=True
    )
    ax_mo02.plot_wireframe(
        phi_mesh, sigma_mesh, mo02_true, label="True", color=colours[0], axlim_clip=True
    )
    ax_pdf.set_zscale("log")
    bottom, _ = ax_pdf.get_zlim()
    ax_pdf.set_zlim(bottom=max(bottom, 1e-7))
    ax_mo10.set_zlim(np.min(mo10_true), np.max(mo10_true))
    ax_mo20.set_zlim(np.min(mo20_true), np.max(mo20_true))
    ax_mo01.set_zlim(np.min(mo01_true), np.max(mo01_true))
    # ax_mo02.set_zlim(np.min(mo02_true), np.max(mo02_true))
    ax_pdf.legend()
    ax_mo10.legend()
    ax_mo20.legend()
    ax_mo01.legend()
    ax_mo02.legend()

    for ax in [ax_pdf, ax_mo10, ax_mo20, ax_mo01, ax_mo02]:
        ax.set_xlabel(r"phi, $\phi$")
        ax.set_ylabel(r"sigma, $\sigma$")
    ax_pdf.set_zlabel("pdf")
    ax_mo10.set_zlabel("mo10")
    ax_mo20.set_zlabel("mo20")
    ax_mo01.set_zlabel("mo01")
    ax_mo02.set_zlabel("mo02")
    fig_path = path / "figs_stationary"
    fig_path.mkdir(511, True, True)
    print(f"Saving kmcs plots at {fig_path}")
    for fig in [fig_pdf, fig_mo10, fig_mo20, fig_mo01, fig_mo02]:
        fig.tight_layout()

    fig_pdf.savefig(fig_path / "comp_pdfs.png")
    fig_mo10.savefig(fig_path / "comp_mo10s.png")
    fig_mo20.savefig(fig_path / "comp_mo20s.png")
    fig_mo01.savefig(fig_path / "comp_mo01s.png")
    fig_mo02.savefig(fig_path / "comp_mo02s.png")

    (fig_path / "3d_proj").mkdir(511, True, True)
    for view, a1, a2 in [["XY", 90, -90], ["XZ", 0, -90], ["YZ", 0, 0]]:
        ax_pdf.view_init(a1, a2)
        ax_mo10.view_init(a1, a2)
        ax_mo20.view_init(a1, a2)
        ax_mo01.view_init(a1, a2)
        ax_mo02.view_init(a1, a2)

        for fig in [fig_pdf, fig_mo10, fig_mo20, fig_mo01, fig_mo02]:
            fig.tight_layout()

        fig_pdf.savefig(fig_path / "3d_proj" / f"comp_pdfs_{view}.png")
        fig_mo10.savefig(fig_path / "3d_proj" / f"comp_mo10s_{view}.png")
        fig_mo20.savefig(fig_path / "3d_proj" / f"comp_mo20s_{view}.png")
        fig_mo01.savefig(fig_path / "3d_proj" / f"comp_mo01s_{view}.png")
        fig_mo02.savefig(fig_path / "3d_proj" / f"comp_mo02s_{view}.png")

    pdf0 = pdf_true
    print("Jef div w.r.t. true pdf")
    for pdf in pdfs:
        jef_div = jeffreys_divergence(pdf0, pdf, [cp0[1] - cp0[0], cs0[1] - cs0[0]])
        print(jef_div)


def load_kms_2D(path):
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
