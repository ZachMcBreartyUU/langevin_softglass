# This file acts as controller for the process, but does not wait for each step to finish
# Manual change of each stage of the regression is required

from subprocess import run
from pathlib import Path

# from test_stationary import analyse_and_plot

# from make_size import do

scratch = Path("/scratch/seismology/zach/paper1_data")
scratch.mkdir(511, True, True)
runs = [
    ["default", int(1e9), 1e-3, 0.016, 1.1, 1e-5, 0.1],
    ["highernoise", int(1e9), 1e-3, 0.016, 1.1, 1e-3, 0.1],
    ["lowernoise", int(1e9), 1e-3, 0.016, 1.1, 1e-7, 0.1],
    ["lowerstress", int(1e9), 1e-3, 0.016, 0.8, 1e-5, 0.1],
    ["loweststress", int(1e9), 1e-3, 0.016, 0.5, 1e-5, 0.1],
    ["highercorrelation", int(1e9), 1e-3, 0.016, 1.1, 1e-5, 0.5],
    # ["lowercorrelation", int(1e9), 1e-3, 0.016, 1.1, 1e-5, 0.01],  # ILLEGAL
    # ["lowestcorrelation", int(1e9), 1e-3, 0.016, 1.1, 1e-5, 0.0],  # ILLEGAL
    ["lowestallowedcorrelation", int(1e9), 1e-3, 0.016, 1.1, 1e-5, 0.032],  # ep1 = 2R
]

# import numpy as np
# from utils import SteadyFP
# import matplotlib.pyplot as plt


# def analyse_and_plot(path, R, m, ep0, ep1):
#     print("Loading kmcs")
#     with np.load(path / "kmcs.npz") as f:
#         centers = f["centers"]
#         pdfs = f["pdfs"]
#         mo1s = f["mo1s"]
#         mo2s = f["mo2s"]
#     c0 = centers[0]
#     sfp = SteadyFP(len(centers[0]), centers[0][1] - centers[0][0])
#     mo1_true = -R * c0 + m * c0**3 - c0**3 * np.abs(c0)
#     mo2_true = (ep0 + ep1 * c0**2) / 2
#     pdf_true = sfp.solve(mo1_true, mo2_true)
#     pdf_true /= np.sum(pdf_true * (c0[1] - c0[0]))

#     fig_pdf, ax_pdf = plt.subplots()
#     fig_mo1, ax_mo1 = plt.subplots()
#     fig_mo2, ax_mo2 = plt.subplots()

#     ax_pdf.plot(c0, pdf_true, label="True")
#     ax_mo1.plot(c0, mo1_true, label="True")
#     ax_mo2.plot(c0, mo2_true, label="True")

#     for i, center, pdf, mo1, mo2 in zip(range(len(centers)), centers, pdfs, mo1s, mo2s):
#         ax_pdf.plot(center, pdf, label=i)
#         ax_mo1.plot(center, mo1, label=i)
#         ax_mo2.plot(center, mo2, label=i)
#     ax_pdf.set_yscale("log")
#     ax_pdf.legend()
#     ax_mo1.legend()
#     ax_mo2.legend()
#     fig_path = path / "figs_stationary"
#     fig_path.mkdir(511, True, True)
#     print(f"Saving kmcs plots at {fig_path}")
#     fig_pdf.savefig(fig_path / "comp_pdfs.png")
#     fig_mo1.savefig(fig_path / "comp_mo1s.png")
#     fig_mo2.savefig(fig_path / "comp_mo2s.png")

# pdf0 = pdf_true
# print("Jef div w.r.t. true pdf")
# for pdf in pdfs[1:]:
#     jef_div = jeffreys_divergence(pdf0, pdf)
#     print(jef_div)


for r in runs:
    # run(f"sbatch generate.sbatch {scratch/r[0]}".split() + list(map(str, r[1:])))

    # run(
    #     f"sbatch do_split_km_h5.sbatch {2} {scratch/r[0]} {r[2]} {25} {2e-3} {True}".split()
    # )

    # analyse_and_plot(scratch / r[0], *r[3:])

    # run(
    #     f"sbatch -o {scratch/r[0] / 'datagen.out'} -e {scratch/r[0] / 'datagen.err'} do_km_h5.sbatch  {scratch/r[0]} {r[2]} {101} {2e-3} {True}".split()
    # )

    run(
        f"sbatch -o {scratch/r[0] / 'regression.out'} -e {scratch/r[0] / 'regression.err'} do_regression.sbatch  {scratch/r[0]} {r[2]} {r[3]} {r[4]} {r[5]} {r[6]}".split()
    )

    # import numpy as np

    # m = r[4]
    # sigma = (2 + m**2 + np.sqrt((2 + m**2) ** 2 - 4)) / (2)
    # run(
    #     [
    #         "sbatch",
    #         "make_size.sbatch",
    #         f"{scratch/r[0]}",
    #         f"{list(map(float, np.logspace(-5, 0, 5)))}",
    #         f"{r[2]}",
    #         f"{sigma}",
    #     ]
    # )
