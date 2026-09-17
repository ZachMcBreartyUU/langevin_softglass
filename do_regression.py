from pathlib import Path

import numpy as np

import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

import sympy as sp
from scipy.optimize import minimize

from generate import load_bootstrap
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

    ax_pdf.plot(centers, np.exp(pdf), "--", label="Data")
    ax_mo1.plot(centers, mo1, "--", label="Data")
    ax_mo2.plot(centers, mo2, "--", label="Data")
    if kmc_err is not None:
        suffix += "_kmcerr"
        pdf_err, mo1_err, mo2_err = kmc_err
        pdf_low = np.exp(pdf - pdf_err)
        pdf_high = np.exp(pdf + pdf_err)
        ax_pdf.fill_between(centers, pdf_low, pdf_high, alpha=0.2)
        ax_mo1.fill_between(centers, mo1 - mo1_err, mo1 + mo1_err, alpha=0.2)
        ax_mo2.fill_between(centers, mo2 - mo2_err, mo2 + mo2_err, alpha=0.2)

    if found_kmc is not None:
        suffix += "_found"
        F_centers, F_pdf, F_mo1, F_mo2 = found_kmc
        ax_pdf.plot(F_centers, np.exp(F_pdf), "-.", label="Found")
        ax_mo1.plot(F_centers, F_mo1, "-.", label="Found")
        ax_mo2.plot(F_centers, F_mo2, "-.", label="Found")
        if found_kmc_err is not None:
            suffix += "err"
            F_pdf_err, F_mo1_err, F_mo2_err = found_kmc_err
            pdf_low = np.exp(F_pdf - F_pdf_err)
            pdf_high = np.exp(F_pdf + F_pdf_err)
            ax_pdf.fill_between(centers, pdf_low, pdf_high, alpha=0.2)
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
    lim = np.max(mo1[(centers > 0) * (centers < 1.2)]) * 1.2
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
def drift_cost(xi, lib, kmc, kmc_err, sfp):
    centers, pdf, drift, diffusion = kmc
    pdf_err, drift_err, diffusion_err = kmc_err
    pdf[pdf < 1e-10] = 1e-10
    trial_drift = lib @ xi

    cost = np.sum(np.abs(drift - trial_drift)) / np.sum(np.abs(drift))

    trial_pdf = sfp.solve(trial_drift, diffusion)
    trial_pdf[trial_pdf < 1e-10] = 1e-10
    trial_pdf /= np.sum(trial_pdf * (centers[1] - centers[0]))

    cost2 = np.trapezoid((pdf - trial_pdf) * np.log(pdf / trial_pdf), centers)
    if not np.isfinite(cost2):
        return np.inf  # cost * 1e8

    return cost + cost2


def diffusion_cost(xi, lib, kmc, kmc_err, sfp):
    centers, pdf, drift, diffusion = kmc
    pdf_err, drift_err, diffusion_err = kmc_err
    pdf[pdf < 1e-10] = 1e-10
    trial_diffusion = lib @ xi
    if np.any(trial_diffusion < 0):
        return np.inf

    cost = np.sum(np.abs(diffusion - trial_diffusion)) / np.sum(np.abs(diffusion))

    trial_pdf = sfp.solve(drift, trial_diffusion)
    trial_pdf[trial_pdf < 1e-10] = 1e-10
    trial_pdf /= np.sum(trial_pdf * (centers[1] - centers[0]))

    cost2 = np.trapezoid((pdf - trial_pdf) * np.log(pdf / trial_pdf), centers)
    if not np.isfinite(cost2):
        return np.inf  # cost * 1e8

    return cost + cost2


# %%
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


# %%
def _bulk_minimise(cost, x0, eval_lib, kmcs, kmc_err, sfp, method: str | None = None):
    values = []
    coeffs = []
    centers, pdfs, mo1s, mo2s = kmcs
    for i in range(len(pdfs)):
        print(i, end="", flush=True)
        kmc = centers, pdfs[i], mo1s[i], mo2s[i]
        res = minimize(cost, x0, args=(eval_lib, kmc, kmc_err, sfp), method=method)
        value = res.fun
        coeff = res.x
        if not res.success:
            print("!", end="")
            value = np.nan
            coeff = np.full_like(coeff, np.nan)
        else:
            print(" ", end="")
        values.append(value)
        coeffs.append(coeff)
    print("")
    if len(values) == 0:
        return np.inf, [np.full_like(x0, np.nan)]
    value_mean = np.nanmean(values)
    # coeff_mean = np.mean(coeffs, axis=0)
    # coeff_err = np.std(coeffs, axis=0)
    return value_mean, coeffs


def SSR_Loop_bulk(cost, lib_func, x_sym, kmcs, kmc_err, sfp, diffusion=False):
    START = 1 if diffusion else 0
    centers, *_ = kmcs
    # make the library using x
    sympy_lib, eval_lib = lib_func(x_sym, centers)
    num_components = len(eval_lib)
    eval_lib = np.asarray(eval_lib).T
    active = np.arange(num_components)
    final_values = []
    final_bulk_coeffs = []  # should all be the same length as the original library
    # final_coeff_errs = []
    print("Pre-SSR regression:", end=" ")
    # value, coeff, coeff_err = _bulk_minimise(
    value, bulk_coeff = _bulk_minimise(
        cost, np.zeros(len(active)), eval_lib[:, active], kmcs, kmc_err, sfp, method
    )
    final_values.append(value)
    final_bulk_coeffs.append(np.asarray(bulk_coeff).T)
    # final_coeff_errs.append(coeff_err)
    for i in range(num_components - 1):
        print(f"SSR Iteration {i}:")
        iteration_values = []
        iteration_bulk_coeffs = []  # will be the shape of tmp active
        # coeff_errs = []
        tmp_actives = []
        for j in range(START, len(active)):
            print(j, end=": ")
            tmp_active = np.delete(active, j)
            bulk_value, bulk_coeffs = _bulk_minimise(
                cost,
                np.zeros(len(tmp_active)),
                eval_lib[:, tmp_active],
                kmcs,
                kmc_err,
                sfp,
                method,
            )
            iteration_values.append(bulk_value)
            iteration_bulk_coeffs.append(bulk_coeffs)
            tmp_actives.append(tmp_active)
        print()
        chosen_iteration = np.nanargmin(iteration_values)

        active = tmp_actives[chosen_iteration]

        chosen_bulk_coeffs = np.asarray(iteration_bulk_coeffs[chosen_iteration]).T
        repacked_bulk_coeffs = np.zeros(
            (num_components, len(iteration_bulk_coeffs[chosen_iteration]))
        )
        repacked_bulk_coeffs[active] = chosen_bulk_coeffs

        final_values.append(iteration_values[chosen_iteration])
        final_bulk_coeffs.append(repacked_bulk_coeffs)

    final_values = np.asarray(final_values)
    final_bulk_coeffs = np.asarray(
        final_bulk_coeffs
    )  # (num_components, num_components, M)
    sympy_lib = np.asarray(sympy_lib)
    return final_values, final_bulk_coeffs, sympy_lib


# %%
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


# %%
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

    (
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
    ) = load_bootstrap(data_path)
    kmc = centers, pdf_mean, mo1_mean, mo2_mean
    kmc_err = pdf_err, mo1_err, mo2_err
    mo2s[mo2s <= 0] = np.min(mo2s[mo2s > 0])
    kmcs = centers, pdfs, mo1s, mo2s
    # kmc = (centers, pdf, mo1, mo2) = load_km(data_path)
    # kmc_err = load_km_err(data_path)

    sfp = SteadyFP(len(centers), centers[1] - centers[0])

    true_drift_func = lambda x: -R * x + m * x**3 - np.abs(x) * x**3
    true_diffu_func = lambda x: (ep0 + ep1 * x**2) / 2

    T_mo1 = true_drift_func(centers)
    T_mo2 = true_diffu_func(centers)
    T_pdf = sfp.solve(T_mo1, T_mo2)
    T_pdf /= np.sum(T_pdf * (centers[1] - centers[0]))
    true_kmc = centers, T_pdf, T_mo1, T_mo2

    # plot_km(
    #     output_path, kmc, true_kmc, found_kmc=None, kmc_err=kmc_err, found_kmc_err=None
    # )

    # perform minimisation with SSR Loop
    x = sp.symbols("x")

    if not load or not (data_path / "SSR_results_err.npz").exists():
        print("Starting drift SSR Loop")
        drift_vals, drift_bulk_coeffs, sympy_drift_lib = SSR_Loop_bulk(
            drift_cost, make_library_drift, x, kmcs, kmc_err, sfp
        )
        print("Starting diffusion SSR Loop")
        diffusion_vals, diffusion_bulk_coeffs, sympy_diffusion_lib = SSR_Loop_bulk(
            diffusion_cost,
            make_library_diffusion,
            x,
            kmcs,
            kmc_err,
            sfp,
            diffusion=True,
        )

        np.savez(
            data_path / "SSR_results_err.npz",
            drift_vals=drift_vals,
            drift_bulk_coeffs=drift_bulk_coeffs,
            diffusion_vals=diffusion_vals,
            diffusion_bulk_coeffs=diffusion_bulk_coeffs,
        )
        print("DONE SSR LOOPS")
    else:
        print("Loading SSR results")
        with np.load(data_path / "SSR_results_err.npz") as f:
            drift_vals = f["drift_vals"]
            drift_bulk_coeffs = f["drift_bulk_coeffs"]

            diffusion_vals = f["diffusion_vals"]
            diffusion_bulk_coeffs = f["diffusion_bulk_coeffs"]

        sympy_drift_lib, _ = make_library_drift(x, centers)
        sympy_diffusion_lib, _ = make_library_diffusion(x, centers)

    drift_mean_coeffs = np.nanmean(drift_bulk_coeffs, axis=-1)
    drift_std_coeffs = np.nanstd(drift_bulk_coeffs, axis=-1)
    diffusion_mean_coeffs = np.nanmean(diffusion_bulk_coeffs, axis=-1)
    diffusion_std_coeffs = np.nanstd(diffusion_bulk_coeffs, axis=-1)

    for v, c, ce in zip(drift_vals, drift_mean_coeffs, drift_std_coeffs):
        print(f"{v:.3e} :", end="")
        for i in range(len(c)):
            if c[i] == 0:
                continue
            if i != 0:
                print("+", end="")
            print(
                f"({c[i]: .3e} +/- {ce[i]:.3e}) {str(sympy_drift_lib[i]).replace('Abs(x)', '|x|'):<5}",
                end=" ",
            )
        print()
    print()

    chosen_drift = -3  ####
    # (N, M)
    chosen_drift_bulk_coeffs = drift_bulk_coeffs[chosen_drift]
    # (M,)
    not_nan = ~np.any(np.isnan(chosen_drift_bulk_coeffs), axis=0)
    # (N, M-nan)
    chosen_drift_bulk_coeffs = chosen_drift_bulk_coeffs[:, not_nan]
    # (M-nan,)
    sympy_drift_bulk = chosen_drift_bulk_coeffs.T @ sympy_drift_lib
    # (M-nan,), f(x)
    func_drift_bulk = [sp.lambdify(x, sympy_drift) for sympy_drift in sympy_drift_bulk]
    # f(x)
    func_drift_mean = sp.lambdify(x, np.mean(sympy_drift_bulk))
    found_drift_bulk = []
    for func_drift in func_drift_bulk:
        fd = func_drift(centers)
        if np.ndim(fd) == 0:
            fd = np.full_like(centers, fd)
        found_drift_bulk.append(fd)
    # (x,)
    found_drift = np.mean(found_drift_bulk, axis=0)
    # (x,)
    found_drift_err = np.std(found_drift_bulk, axis=0)

    for v, c, ce in zip(diffusion_vals, diffusion_mean_coeffs, diffusion_std_coeffs):
        print(f"{v:.3e} : sqrt(", end="")
        for i in range(len(c)):
            if c[i] == 0:
                continue
            if i != 0:
                print("+", end="")
            print(
                f"({2 * c[i]: .3e} +/- {2 * ce[i]:.3e}) {str(sympy_diffusion_lib[i]):<5}",
                end=" ",
            )
        print(")")
    print()

    if ep1 == 0:
        chosen_diffusion = -1
    else:
        chosen_diffusion = -2  ####
    chosen_diffusion_bulk_coeffs = diffusion_bulk_coeffs[chosen_diffusion]
    not_nan = ~np.any(np.isnan(chosen_diffusion_bulk_coeffs), axis=0)
    chosen_diffusion_bulk_coeffs = chosen_diffusion_bulk_coeffs[:, not_nan]
    sympy_diffusion_bulk = chosen_diffusion_bulk_coeffs.T @ sympy_diffusion_lib
    func_diffusion_bulk = [
        sp.lambdify(x, sympy_diffusion) for sympy_diffusion in sympy_diffusion_bulk
    ]
    func_diffusion_mean = sp.lambdify(x, np.mean(sympy_diffusion_bulk))
    found_diffusion_bulk = []
    for func_diffusion in func_diffusion_bulk:
        fd = func_diffusion(centers)
        if np.ndim(fd) == 0:
            fd = np.full_like(centers, fd)
        found_diffusion_bulk.append(fd)
    found_diffusion = np.mean(found_diffusion_bulk, axis=0)
    found_diffusion_err = np.std(found_diffusion_bulk, axis=0)

    found_pdf_bulk = []
    for fdrift, fdiffusion in zip(found_drift_bulk, found_diffusion_bulk):
        fpdf = sfp.solve(fdrift, fdiffusion)
        fpdf /= np.sum(fpdf * (centers[1] - centers[0]))
        found_pdf_bulk.append(fpdf)

    found_pdf = np.mean(np.log(found_pdf_bulk), axis=0)
    found_pdf -= np.log(np.sum(np.exp(found_pdf) * (centers[1] - centers[0])))
    found_pdf_err = np.std(np.log(found_pdf_bulk), axis=0)

    # found_pdf = sfp.solve(found_drift, found_diffusion)
    # found_pdf /= np.sum(found_pdf * (centers[1] - centers[0]))

    found_kmc = (centers, found_pdf, found_drift, found_diffusion)
    found_kmc_err = (found_pdf_err, found_drift_err, found_diffusion_err)

    print("Chosen:")
    print(sp.N(drift_mean_coeffs[chosen_drift] @ sympy_drift_lib, 3))
    print(
        sp.sqrt(
            sp.N(2 * diffusion_mean_coeffs[chosen_diffusion] @ sympy_diffusion_lib, 3)
        )
    )

    print("True:")
    print(-R * x + m * x**3 - x**3 * sp.Abs(x))
    print(sp.sqrt(ep0 + ep1 * x**2))

    # plot found pdf / drift / diffusion on top of data
    plot_km(output_path, kmc, true_kmc, found_kmc, kmc_err, found_kmc_err)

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
            int(1e7), 0.0, dt, func_drift_mean, func_diffusion_mean, rng_pred
        )
        np.savez(
            data_path / "prediction.npz",
            time=time,
            true_traj=true_trajectory,
            found_traj=found_trajectory,
        )

    from sklearn.metrics import r2_score

    print(f"Prediction R2 score is {r2_score(true_trajectory, found_trajectory)}")

    prediction_skip = 1000
    fig, ax = plt.subplots()
    ax.plot(
        time[::prediction_skip],
        true_trajectory[::prediction_skip],
        alpha=1.0,
        label="True",
    )
    ax.plot([])  # shifts colour palette
    ax.plot(
        time[::prediction_skip],
        found_trajectory[::prediction_skip],
        alpha=0.7,
        label="Prediction",
    )
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Trajectory, $x(t)$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path / "prediction.png")
    plt.show()

    fig, ax = plt.subplots()
    ax.plot(time[::prediction_skip], true_trajectory[::prediction_skip], label="True")
    ax.plot([])  # shifts colour palette
    ax.plot(
        time[::prediction_skip],
        found_trajectory[::prediction_skip]
        - np.min(found_trajectory[::prediction_skip])
        + np.max(true_trajectory[::prediction_skip]),
        label="Prediction",
    )
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Trajectory, $x(t)$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path / "prediction_offset.png")
    plt.show()

    fig, ax = plt.subplots()
    ax.plot(time[::prediction_skip], true_trajectory[::prediction_skip], label="True")
    ax.plot([])  # shifts colour palette
    ax.plot(
        time[::prediction_skip],
        true_trajectory[::prediction_skip] - found_trajectory[::prediction_skip],
        label="Prediction Difference",
    )
    ax.set_xlabel("Time, $t$")
    ax.set_ylabel("Trajectory, $x(t)$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path / "prediction_difference.png")
    plt.show()

    fig, ax = plt.subplots()
    ax.plot(
        [min(true_trajectory), max(true_trajectory)],
        [min(true_trajectory), max(true_trajectory)],
        label="y=x",
        alpha=0.4,
        color="red",
    )
    ax.scatter(
        true_trajectory[::prediction_skip],
        found_trajectory[::prediction_skip],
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
    print("Prediction finished")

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
