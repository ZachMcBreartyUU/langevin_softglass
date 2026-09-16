from pathlib import Path

import numpy as np

import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

import sympy as sp
from scipy.optimize import minimize

from generate import load_km, load_km_err
from utils import SteadyFP

mpl.rcParams["font.size"] = 15
method = "Powell"
# method="BFGS"
# method = "Nelder-Mead"


# %%
def plot_km(path, kmc, true_kmc=None, found_kmc=None, kmc_err=None, found_kmc_err=None):
    suffix = ""
    centers, pdf, mo1, mo2 = kmc
    fig_pdf, ax_pdf = plt.subplots()
    fig_mo1, ax_mo1 = plt.subplots()
    fig_mo2, ax_mo2 = plt.subplots()
    if true_kmc is not None:
        suffix += "_true"
        T_centers, T_pdf, T_mo1, T_mo2 = true_kmc
        ax_pdf.plot(T_centers, T_pdf, label="True")
        ax_mo1.plot(T_centers, T_mo1, label="True")
        ax_mo2.plot(T_centers, T_mo2, label="True")
        ax_pdf.fill_between([], [], [])
        ax_mo1.fill_between([], [], [])
        ax_mo2.fill_between([], [], [])

    ax_pdf.plot(centers, pdf, "--", label="Data")
    ax_mo1.plot(centers, mo1, "--", label="Data")
    ax_mo2.plot(centers, mo2, "--", label="Data")
    if kmc_err is not None:
        suffix += "_kmcerr"
        pdf_err, mo1_err, mo2_err = kmc_err
        ax_pdf.fill_between(centers, pdf - pdf_err, pdf + pdf_err, alpha=0.2)
        ax_mo1.fill_between(centers, mo1 - mo1_err, mo1 + mo1_err, alpha=0.2)
        ax_mo2.fill_between(centers, mo2 - mo2_err, mo2 + mo2_err, alpha=0.2)

    if found_kmc is not None:
        suffix += "_found"
        F_centers, F_pdf, F_mo1, F_mo2 = found_kmc
        ax_pdf.plot(F_centers, F_pdf, "-.", label="Found")
        ax_mo1.plot(F_centers, F_mo1, "-.", label="Found")
        ax_mo2.plot(F_centers, F_mo2, "-.", label="Found")
        if found_kmc_err is not None:
            suffix += "err"
            F_pdf_err, F_mo1_err, F_mo2_err = found_kmc_err
            ax_pdf.fill_between(
                centers, F_pdf - F_pdf_err, F_pdf + F_pdf_err, alpha=0.2
            )
            ax_mo1.fill_between(
                centers, F_mo1 - F_mo1_err, F_mo1 + F_mo1_err, alpha=0.2
            )
            ax_mo2.fill_between(
                centers, F_mo2 - F_mo2_err, F_mo2 + F_mo2_err, alpha=0.2
            )

    if found_kmc is not None or true_kmc is not None:
        ax_pdf.legend()
        ax_mo1.legend(loc="lower left")
        ax_mo2.legend(loc="lower left")

    ax_pdf.set_xlabel("$x$")
    ax_pdf.set_ylabel("$PDF(x)$")
    fig_pdf.tight_layout()
    # fig_pdf.savefig(path / f"pdf{suffix}.png")
    ax_pdf.set_yscale("log")
    fig_pdf.tight_layout()
    fig_pdf.savefig(path / f"pdf_log{suffix}.png")

    ax_mo1.set_xlabel("$x$")
    ax_mo1.set_ylabel("$m^{(1)}(x)$")
    fig_mo1.tight_layout()
    # fig_mo1.savefig(path / f"moment1{suffix}.png")

    ax_mo2.set_xlabel("$x$")
    ax_mo2.set_ylabel("$m^{(2)}(x)$")
    fig_mo2.tight_layout()
    # fig_mo2.savefig(path / f"moment2{suffix}.png")
    # set min max of the y axis to be the 'true' dataset only
    if true_kmc is not None:
        T_centers, T_pdf, T_mo1, T_mo2 = true_kmc

        true_min_mo1 = np.min(T_mo1)
        true_max_mo1 = np.max(T_mo1)
        range_1 = true_max_mo1 - true_min_mo1
        ax_mo1.set_ylim(true_min_mo1 - range_1 / 8, true_max_mo1 + range_1 / 8)

        true_min_mo2 = np.min(T_mo2)
        true_max_mo2 = np.max(T_mo2)
        range_2 = true_max_mo2 - true_min_mo2
        ax_mo2.set_ylim(true_min_mo2 - range_2 / 8, true_max_mo2 + range_2 / 8)
        fig_mo1.tight_layout()
        fig_mo2.tight_layout()

    fig_mo1.savefig(path / f"moment1{suffix}.png")
    fig_mo2.savefig(path / f"moment2{suffix}.png")

    ax_mo1_inset: plt.Axes = inset_axes(
        ax_mo1, width="50%", height="40%", loc="upper right"
    )
    ax_mo2_inset: plt.Axes = inset_axes(
        ax_mo2, width="40%", height="40%", loc="upper center"
    )
    dcenters = centers[1] - centers[0]
    inset_mask = (-dcenters * 3.1 <= centers) * (
        centers <= +dcenters * 3.1
    )  # centers >= 0  # * (centers <= centers[len(centers) // 2 + 10])

    if true_kmc is not None:
        T_centers, T_pdf, T_mo1, T_mo2 = true_kmc
        ax_mo1_inset.plot(T_centers, T_mo1)
        ax_mo2_inset.plot(T_centers[inset_mask], T_mo2[inset_mask])
        ax_mo1_inset.fill_between([], [], [])
        ax_mo2_inset.fill_between([], [], [])

    ax_mo1_inset.plot(centers, mo1, "--")
    ax_mo2_inset.plot(centers[inset_mask], mo2[inset_mask], "--")
    if kmc_err is not None:
        pdf_err, mo1_err, mo2_err = kmc_err
        ax_mo1_inset.fill_between(centers, mo1 - mo1_err, mo1 + mo1_err, alpha=0.2)
        ax_mo2_inset.fill_between(
            centers[inset_mask],
            (mo2 - mo2_err)[inset_mask],
            (mo2 + mo2_err)[inset_mask],
            alpha=0.2,
        )

    if found_kmc is not None:
        F_centers, F_pdf, F_mo1, F_mo2 = found_kmc
        ax_mo1_inset.plot(F_centers, F_mo1, "-.")
        ax_mo2_inset.plot(F_centers[inset_mask], F_mo2[inset_mask], "-.")
        if found_kmc_err is not None:
            F_pdf_err, F_mo1_err, F_mo2_err = found_kmc_err
            ax_mo1_inset.fill_between(
                F_centers, F_mo1 - F_mo1_err, F_mo1 + F_mo1_err, alpha=0.2
            )
            ax_mo2_inset.fill_between(
                F_centers[inset_mask],
                (F_mo2 - F_mo2_err)[inset_mask],
                (F_mo2 + F_mo2_err)[inset_mask],
                alpha=0.2,
            )

    # limit for the inset is the largest peak between the +/- 1.2
    lim = np.max(np.abs(mo1)[(centers > 0) * (centers < 1.2)]) * 1.2
    mask = np.nonzero((mo1 > -lim) * (mo1 < lim) * (centers > -1.2) * (centers < 1.2))[
        0
    ]
    ax_mo1_inset.set_ylim(-lim, lim)
    ax_mo1_inset.set_xlim(centers[mask[0]], centers[mask[-1]])
    ax_mo2_inset.set_yscale("log")
    # ax_mo2_inset.set_xscale("log")
    # fig_mo1.tight_layout() # This will cause warnings,
    # fig_mo2.tight_layout() # Graph should already be tight layout from before
    fig_mo1.savefig(path / f"moment1{suffix}_inset.png")
    fig_mo2.savefig(path / f"moment2{suffix}_inset.png")

    plt.show()
    plt.close(fig_pdf)
    plt.close(fig_mo1)
    plt.close(fig_mo2)


# %%
def drift_cost(xi, lib, kmc, sfp):
    centers, pdf, drift, diffusion = kmc
    trial_drift = lib @ xi

    cost = np.sum(np.abs(drift - trial_drift) ** 1) / np.sum(np.abs(drift) ** 1)

    trial_pdf = sfp.solve(trial_drift, diffusion)
    trial_pdf[trial_pdf < 1e-10] = 1e-10
    trial_pdf /= np.sum(trial_pdf * (centers[1] - centers[0]))

    cost += np.trapezoid((pdf - trial_pdf) * np.log(pdf / trial_pdf), centers)

    return cost


def diffusion_cost(xi, lib, kmc, sfp):
    centers, pdf, drift, diffusion = kmc
    trial_diffusion = lib @ xi

    cost = np.sum(np.abs(diffusion - trial_diffusion) ** 1) / np.sum(
        np.abs(diffusion) ** 1
    )

    trial_pdf = sfp.solve(drift, trial_diffusion)
    trial_pdf[trial_pdf < 1e-10] = 1e-10
    trial_pdf /= np.sum(trial_pdf * (centers[1] - centers[0]))

    cost += np.trapezoid((pdf - trial_pdf) * np.log(pdf / trial_pdf), centers)

    return cost


method = "Powell"


# method="BFGS"
# method = "Nelder-Mead"
def make_library_drift(x_sym, centers):
    sympy_lib = []
    eval_lib = []
    for i in range(1, 6):
        if i % 2 == 0:
            sympy_lib.append(x_sym ** (i - 1) * sp.Abs(x_sym))
            eval_lib.append(centers ** (i - 1) * np.abs(centers))
        else:
            sympy_lib.append(x_sym**i)
            eval_lib.append(centers**i)
    sympy_lib = np.array(sympy_lib)
    eval_lib = np.array(eval_lib)
    return sympy_lib, eval_lib


def make_library_diffusion(x_sym, centers):
    sympy_lib = []
    eval_lib = []
    for i in range(0, 4):
        sympy_lib.append(x_sym ** (2 * i))
        eval_lib.append(centers ** (2 * i))
    sympy_lib = np.array(sympy_lib)
    eval_lib = np.array(eval_lib)
    return sympy_lib, eval_lib


def SSR_Loop_drift(x_sym, kmc, sfp):
    centers, pdf, drift, diffusion = kmc
    # make the library using x
    sympy_lib, eval_lib = make_library_drift(x_sym, centers)
    num_components = len(eval_lib)
    eval_lib = np.asarray(eval_lib).T
    active = np.arange(num_components)
    final_values = []
    final_coeffs = []

    res = minimize(
        drift_cost,
        np.zeros(len(active)),
        args=(eval_lib[:, active], kmc, sfp),
        method=method,
    )
    value = res.fun
    coeff = res.x
    if not res.success:
        print(res)

    final_values.append(value)
    final_coeffs.append(coeff)
    for i in range(num_components - 1):
        values = []
        coeffs = []
        tmp_actives = []
        for j in range(len(active)):
            tmp_active = np.delete(active, j)

            res = minimize(
                drift_cost,
                np.zeros(len(tmp_active)),
                args=(eval_lib[:, tmp_active], kmc, sfp),
                method=method,
            )
            value = res.fun
            coeff = res.x
            if not res.success:
                print(res)

            values.append(value)
            coeffs.append(coeff)
            tmp_actives.append(tmp_active)

        chosen = np.argmin(values)

        active = tmp_actives[chosen]
        final_values.append(values[chosen])
        coef = np.zeros(num_components)
        coef[active] = coeffs[chosen]
        final_coeffs.append(coef)
    final_values = np.asarray(final_values)
    final_coeffs = np.asarray(final_coeffs)
    sympy_lib = np.asarray(sympy_lib)
    return final_values, final_coeffs, sympy_lib


def SSR_Loop_diffusion(x_sym, kmc, sfp):
    centers, pdf, drift, diffusion = kmc
    # make the library using x
    sympy_lib, eval_lib = make_library_diffusion(x_sym, centers)
    num_components = len(eval_lib)
    eval_lib = np.asarray(eval_lib).T
    active = np.arange(num_components)
    final_values = []
    final_coeffs = []

    xi0 = np.zeros(len(active))
    direc = np.eye(len(active))
    direc[0] *= np.min(diffusion)
    # xi0[0] = 1.0
    res = minimize(
        diffusion_cost,
        xi0,
        args=(eval_lib[:, active], kmc, sfp),
        method=method,
        # bounds=(0, None),
        options={"direc": direc},
    )
    value = res.fun
    coeff = res.x
    if not res.success:
        print(res)

    final_values.append(value)
    final_coeffs.append(coeff)
    for i in range(num_components - 1):
        values = []
        coeffs = []
        tmp_actives = []
        for j in range(1, len(active)):
            tmp_active = np.delete(active, j)
            xi0 = np.zeros(len(tmp_active))
            # xi0[1:] = 1.0

            direc = np.eye(len(tmp_active))
            direc[0] *= np.min(diffusion)

            res = minimize(
                diffusion_cost,
                xi0,
                args=(eval_lib[:, tmp_active], kmc, sfp),
                method=method,
                # bounds=(0, None),
                options={"direc": direc},
            )
            value = res.fun
            coeff = res.x
            if not res.success:
                print(res)

            values.append(value)
            coeffs.append(coeff)
            tmp_actives.append(tmp_active)
        # print(tmp_actives)
        # print(values)
        # print(coeffs)
        for k in range(len(values)):
            print(k, values[k], coeffs[k] @ sympy_lib[tmp_actives[k]])
        print()
        chosen = np.argmin(values)

        active = tmp_actives[chosen]
        final_values.append(values[chosen])
        coef = np.zeros(num_components)
        coef[active] = coeffs[chosen]
        final_coeffs.append(coef)
    final_values = np.asarray(final_values)
    final_coeffs = np.asarray(final_coeffs)
    sympy_lib = np.asarray(sympy_lib)
    return final_values, final_coeffs, sympy_lib


def get_trajectory_simple(N: int, x0, dt, drift_func, diffusion_func, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    time = np.arange(N, dtype=float) * dt
    x = np.zeros_like(time)
    dbeta = rng.normal(0, np.sqrt(dt), int(N - 1))
    x[0] = x0
    for i in range(N - 1):
        drift = drift_func(x[i])
        diffusion = np.sqrt(2 * diffusion_func(x[i]))
        x[i + 1] = x[i] + drift * dt + diffusion * dbeta[i]
    return time, x


def do_regression(
    data_path: Path,
    dt: float,
    R: float,
    m: float,
    ep0: float,
    ep1: float,
    load: bool = False,
    pred_seed=None,
):
    """load: if able, load the saved SSR results"""
    data_path.mkdir(511, True, True)
    folder_name = data_path.name
    output_path = data_path / folder_name
    output_path.mkdir(511, True, True)
    kmc = (centers, pdf, mo1, mo2) = load_km(data_path)
    kmc_err = load_km_err(data_path)

    sfp = SteadyFP(len(centers), centers[1] - centers[0])

    true_drift_func = lambda x: -R * x + m * x**3 - np.abs(x) * x**3
    true_diffu_func = lambda x: (ep0 + ep1 * x**2) / 2

    T_mo1 = true_drift_func(centers)
    T_mo2 = true_diffu_func(centers)
    T_pdf = sfp.solve(T_mo1, T_mo2)
    T_pdf /= np.sum(T_pdf * (centers[1] - centers[0]))
    true_kmc = centers, T_pdf, T_mo1, T_mo2

    plot_km(
        output_path, kmc, true_kmc, found_kmc=None, kmc_err=kmc_err, found_kmc_err=None
    )

    # %%
    # perform minimisation with SSR Loop
    x = sp.symbols("x")

    if not load or not (data_path / "SSR_results.npz").exists():
        print("Starting drift SSR Loop")
        drift_vals, drift_coeffs, sympy_drift_lib = SSR_Loop_drift(x, kmc, sfp)
        print("Starting diffusion SSR Loop")
        diffusion_vals, diffusion_coeffs, sympy_diffusion_lib = SSR_Loop_diffusion(
            x, kmc, sfp
        )

        np.savez(
            data_path / "SSR_results.npz",
            drift_vals=drift_vals,
            drift_coeffs=drift_coeffs,
            diffusion_vals=diffusion_vals,
            diffusion_coeffs=diffusion_coeffs,
        )
        print("DONE SSR LOOPS")
    else:
        print("Loading SSR results")
        with np.load(data_path / "SSR_results.npz") as f:
            drift_vals = f["drift_vals"]
            drift_coeffs = f["drift_coeffs"]
            diffusion_vals = f["diffusion_vals"]
            diffusion_coeffs = f["diffusion_coeffs"]
        sympy_drift_lib, _ = make_library_drift(x, centers)
        sympy_diffusion_lib, _ = make_library_diffusion(x, centers)

    # %%
    for v, c in zip(drift_vals, drift_coeffs):
        print(f"{v:.3e} :", c @ sympy_drift_lib)
    print()
    chosen = -3  ####
    chosen_drift_coeff = drift_coeffs[chosen]
    sympy_drift = chosen_drift_coeff @ sympy_drift_lib
    func_drift = sp.lambdify(x, sympy_drift)
    for v, c in zip(diffusion_vals, diffusion_coeffs):
        print(f"{v:.3e} : ", sp.sqrt(2 * c @ sympy_diffusion_lib))
    print()
    if ep1 == 0:
        chosen = -1
    else:
        chosen = -2  ####
    chosen_diffusion_coeffs = diffusion_coeffs[chosen]
    sympy_diffusion = chosen_diffusion_coeffs @ sympy_diffusion_lib
    func_diffusion = sp.lambdify(x, sympy_diffusion)

    found_drift = func_drift(centers)
    if np.ndim(found_drift) == 0:
        found_drift = np.full_like(centers, found_drift)
    found_diffusion = func_diffusion(centers)
    if np.ndim(found_diffusion) == 0:
        found_diffusion = np.full_like(centers, found_diffusion)
    found_pdf = sfp.solve(found_drift, found_diffusion)
    found_pdf /= np.sum(found_pdf * (centers[1] - centers[0]))
    found_kmc = (centers, found_pdf, found_drift, found_diffusion)

    print("chosen:")
    print(chosen_drift_coeff @ sympy_drift_lib)
    print(sp.sqrt(2 * chosen_diffusion_coeffs @ sympy_diffusion_lib))

    print("true:")
    print(-R * x + m * x**3 - x**3 * sp.Abs(x))
    print(sp.sqrt(ep0 + ep1 * x**2))

    # plot found pdf / drift / diffusion on top of data
    plot_km(output_path, kmc, true_kmc, found_kmc, kmc_err, found_kmc_err=None)

    # %%
    # make and plot prediction

    # pred_seed = time_ns()
    if load and (data_path / "prediction.npz").exists():
        print("Loading Prediction")
        with np.load(data_path / "prediction.npz") as f:
            time = f["time"]
            true_trajectory = f["true_traj"]
            found_trajectory = f["found_traj"]
    else:
        print("Making Prediction")
        rng_pred = np.random.default_rng(pred_seed)
        time, true_trajectory = get_trajectory_simple(
            int(1e7), 0.0, dt, true_drift_func, true_diffu_func, rng_pred
        )
        ### reset the rng
        rng_pred = np.random.default_rng(pred_seed)
        time, found_trajectory = get_trajectory_simple(
            int(1e7), 0.0, dt, func_drift, func_diffusion, rng_pred
        )
        np.savez(
            data_path / "prediction.npz",
            time=time,
            true_traj=true_trajectory,
            found_traj=found_trajectory,
        )

    # %%
    fig, ax = plt.subplots()
    ax.plot(time[::10], true_trajectory[::10], alpha=1.0, label="True")
    ax.plot([])  # shifts colour palette
    ax.plot(time[::10], found_trajectory[::10], alpha=0.7, label="Prediction")
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Trajectory, $x(t)$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path / "prediction.png")
    plt.show()

    # %%
    fig, ax = plt.subplots()
    ax.plot(time[::10], true_trajectory[::10], label="True")
    ax.plot([])  # shifts colour palette
    ax.plot(
        time[::10],
        found_trajectory[::10]
        - np.min(found_trajectory[::10])
        + np.max(true_trajectory[::10]),
        label="Prediction",
    )
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Trajectory, $x(t)$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path / "prediction_offset.png")
    plt.show()

    # %%
    fig, ax = plt.subplots()
    ax.plot(
        [min(true_trajectory), max(true_trajectory)],
        [min(true_trajectory), max(true_trajectory)],
        label="y=x",
        color="red",
    )
    ax.scatter(
        true_trajectory[::1000],
        found_trajectory[::1000],
        s=plt.rcParams["lines.markersize"] ** 2 / 2,
        marker="+",
        alpha=0.4,
    )
    ax.set_xlabel("Data Trajectory, $x(t)$")
    ax.set_ylabel(r"Predicted Trajectory, $\tilde{x}(t)$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path / "prediction_scatter_yx.png")
    plt.show()

    # %%

    ### NEEDS COMPLETE REWRITE ###
    # ### Calc P(S) = P(x^4) = P(x) / 4x^3 ###
    # ### Compare to theory P(S) ~ 1/S^{5/4 + d/2} ; d = R / ep1 ###
    # if ep1 == 0:
    #     print("ep1 = 0, skipping size scaling law")
    # else:
    #     mask = centers > 1e-10
    #     S = centers[mask] ** 4
    #     S_km = pdf[mask] / (4 * centers[mask] ** 3)
    #     S_found = found_pdf[mask] / (4 * centers[mask] ** 3)

    #     delta = R / ep1
    #     A = ep1 / ep0
    #     switch = np.argmin(np.abs(S - (1 / A) ** 2))
    #     S_theory = 1 / S ** (5 / 4 + delta / 2)
    #     S_theory *= S_km[switch + 10] / S_theory[switch + 10]

    #     fig, ax = plt.subplots()
    #     ax.plot(S, S_theory, label=r"$S^{-5/4-\delta/2}$")
    #     ax.plot(S, S_km, "--", label="Data")
    #     ax.plot(S, S_found, "-.", label="Found")

    #     ax.set_xlabel("Size, $S$")
    #     ax.set_ylabel("Probability Distribution of Size, $P(S)$")
    #     ax.legend()
    #     ax.set_xscale("log")
    #     ax.set_yscale("log")
    #     fig.tight_layout()
    #     fig.savefig(output_path / "size_scaling.png")

    #     S_theory2 = 1 / S ** (3 / 4)
    #     S_theory2 *= S_km[0] / S_theory2[0]

    #     fig, ax = plt.subplots()
    #     ax.plot(S, S_theory2, label=r"$S^{-3/4}$")
    #     ax.plot(S, S_theory, label=r"$S^{-5/4-\delta/2}$")
    #     ax.plot(S, S_km, "--", label="Data")
    #     ax.plot(S, S_found, "-.", label="Found")

    #     ax.set_xlabel("Size, $S$")
    #     ax.set_ylabel("Probability Distribution of Size, $P(S)$")
    #     ax.set_xscale("log")
    #     ax.set_yscale("log")

    #     ax.legend()
    #     fig.tight_layout()
    #     fig.savefig(output_path / "size_scaling2.png")


# %%
if __name__ == "__main__":
    from pathlib import Path
    import sys

    path = Path(sys.argv[1])
    dt = float(sys.argv[2])
    R = float(sys.argv[3])
    m = float(sys.argv[4])
    ep0 = float(sys.argv[5])
    ep1 = float(sys.argv[6])

    do_regression(
        path, dt, R, m, ep0, ep1, True, pred_seed=int((dt + R + m + ep0 + ep1) * 1e7)
    )
