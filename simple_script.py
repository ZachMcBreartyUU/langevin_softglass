# %%
from time import time_ns

import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from scipy.optimize import minimize
from pathlib import Path

from generate import generate, do_km, load_km, do_km_h5
from utils import SteadyFP
from sys import stderr


# %%
def plot_km(path, kmc, true_kmc=None, found_kmc=None):
    suffix = ""
    centers, pdf, mo1, mo2 = kmc
    fig_path = path / "figs"
    fig_path.mkdir(511, True, True)
    fig_pdf, ax_pdf = plt.subplots()
    fig_mo1, ax_mo1 = plt.subplots()
    fig_mo2, ax_mo2 = plt.subplots()
    if true_kmc is not None:
        suffix += "_true"
        T_centers, T_pdf, T_mo1, T_mo2 = true_kmc
        ax_pdf.plot(T_centers, T_pdf, label="True")
        ax_mo1.plot(T_centers, T_mo1, label="True")
        ax_mo2.plot(T_centers, T_mo2, label="True")

    ax_pdf.plot(centers, pdf, label="KM")
    ax_mo1.plot(centers, mo1, label="KM")
    ax_mo2.plot(centers, mo2, label="KM")

    if found_kmc is not None:
        suffix += "_found"
        F_centers, F_pdf, F_mo1, F_mo2 = found_kmc
        ax_pdf.plot(F_centers, F_pdf, label="Found")
        ax_mo1.plot(F_centers, F_mo1, label="Found")
        ax_mo2.plot(F_centers, F_mo2, label="Found")

    if found_kmc is not None or true_kmc is not None:
        ax_pdf.legend()
        ax_mo1.legend()
        ax_mo2.legend()

    ax_pdf.set_xlabel("$x$")
    ax_pdf.set_ylabel("$PDF(x)$")
    fig_pdf.savefig(fig_path / f"pdf{suffix}.png")
    ax_pdf.set_yscale("log")
    fig_pdf.savefig(fig_path / f"pdf_log{suffix}.png")

    ax_mo1.set_xlabel("$x$")
    ax_mo1.set_ylabel("$m^{(1)}(x)$")
    fig_mo1.savefig(fig_path / f"moment1{suffix}.png")

    ax_mo2.set_xlabel("$x$")
    ax_mo2.set_ylabel("$m^{(2)}(x)$")
    fig_mo2.savefig(fig_path / f"moment2{suffix}.png")
    # set min max of the y axis to be the 'true' dataset only
    if true_kmc is not None:
        true_min_mo1 = np.min(T_mo1)
        true_max_mo1 = np.max(T_mo1)
        range_1 = true_max_mo1 - true_min_mo1
        ax_mo1.set_ylim(true_min_mo1 - range_1 / 8, true_max_mo1 + range_1 / 8)

        true_min_mo2 = np.min(T_mo2)
        true_max_mo2 = np.max(T_mo2)
        range_2 = true_max_mo2 - true_min_mo2
        ax_mo2.set_ylim(true_min_mo2 - range_2 / 8, true_max_mo2 + range_2 / 8)

        fig_mo1.savefig(fig_path / f"moment1_zoom_true{suffix}.png")
        fig_mo2.savefig(fig_path / f"moment2_zoom_true{suffix}.png")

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


def SSR_Loop_drift(x_sym, kmc, sfp):
    centers, pdf, drift, diffusion = kmc
    # make the library using x
    sympy_lib = []
    eval_lib = []
    for i in range(1, 6):
        if i % 2 == 0:
            sympy_lib.append(x_sym ** (i - 1) * sp.Abs(x_sym))
            eval_lib.append(centers ** (i - 1) * np.abs(centers))
        else:
            sympy_lib.append(x_sym**i)
            eval_lib.append(centers**i)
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
        print(res, file=stderr)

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
                print(res, file=stderr)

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
    sympy_lib = []
    eval_lib = []
    for i in range(0, 4):
        sympy_lib.append(x_sym ** (2 * i))
        eval_lib.append(centers ** (2 * i))
    num_components = len(eval_lib)
    eval_lib = np.asarray(eval_lib).T
    active = np.arange(num_components)
    final_values = []
    final_coeffs = []

    xi0 = np.zeros(len(active))
    # xi0[0] = 1.0
    res = minimize(
        diffusion_cost,
        xi0,
        args=(eval_lib[:, active], kmc, sfp),
        method=method,
    )
    value = res.fun
    coeff = res.x
    if not res.success:
        print(res, file=stderr)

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

            res = minimize(
                diffusion_cost,
                xi0,
                args=(eval_lib[:, tmp_active], kmc, sfp),
                method=method,
            )
            value = res.fun
            coeff = res.x
            if not res.success:
                print(res, file=stderr)

            values.append(value)
            coeffs.append(coeff)
            tmp_actives.append(tmp_active)
        # print(tmp_actives)
        # print(values)
        # print(coeffs)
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


# %%


def thing(
    data_path, output_path, N_timesteps, R, m, ep0, ep1, datagen=False, kmgen=False
):
    data_path.mkdir(511, True, True)
    output_path.mkdir(511, True, True)
    with open(output_path / "output.out", "w") as out_file:
        # %%
        from subprocess import run

        if datagen:
            print("Starting data generation with Julia", file=out_file)
            run(
                f"julia generate.jl {data_path} {N_timesteps} {dt} {R} {m} {ep0} {ep1}".split()
            )
            print("Finished data generation with Julia", file=out_file)

        # generate(path, dt, N_timesteps, R, m, ep0, ep1, seed) # Alternative to generate using python, though probably slower

        # %%
        if kmgen:
            print("Starting KM generation with Python", flush=True, file=out_file)
            do_km_h5(data_path, dt, N_km, bw, flip_x=True)
            print("Finished KM generation with Python", flush=True, file=out_file)
        kmc = (centers, pdf, mo1, mo2) = load_km(data_path)

        sfp = SteadyFP(len(centers), centers[1] - centers[0])

        true_drift_func = lambda x: -R * x + m * x**3 - np.abs(x) * x**3
        true_diffu_func = lambda x: (ep0 + ep1 * x**2) / 2

        T_mo1 = true_drift_func(centers)
        T_mo2 = true_diffu_func(centers)
        T_pdf = sfp.solve(T_mo1, T_mo2)
        T_pdf /= np.sum(T_pdf * (centers[1] - centers[0]))
        true_kmc = centers, T_pdf, T_mo1, T_mo2

        plot_km(output_path, kmc, true_kmc, None)

        # %%
        # perform minimisation with SSR Loop
        x = sp.symbols("x")

        print("Starting drift SSR Loop", file=out_file)
        drift_vals, drift_coeffs, sympy_drift_lib = SSR_Loop_drift(x, kmc, sfp)
        print("Starting diffusion SSR Loop", file=out_file)
        diffusion_vals, diffusion_coeffs, sympy_diffusion_lib = SSR_Loop_diffusion(
            x, kmc, sfp
        )

        # %%
        for v, c in zip(drift_vals, drift_coeffs):
            print(f"{v:.3e} :", c @ sympy_drift_lib, file=out_file)
        print(file=out_file)
        chosen = -3  ####
        chosen_drift_coeff = drift_coeffs[chosen]
        sympy_drift = chosen_drift_coeff @ sympy_drift_lib
        func_drift = sp.lambdify(x, sympy_drift)
        for v, c in zip(diffusion_vals, diffusion_coeffs):
            print(f"{v:.3e} : ", sp.sqrt(2 * c @ sympy_diffusion_lib), file=out_file)
        print(file=out_file)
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

        print("chosen:", file=out_file)
        print(chosen_drift_coeff @ sympy_drift_lib, file=out_file)
        print(sp.sqrt(2 * chosen_diffusion_coeffs @ sympy_diffusion_lib), file=out_file)

        # plot found pdf / drift / diffusion on top of data
        plot_km(output_path, kmc, true_kmc, found_kmc)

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
        # make and plot prediction

        pred_seed = time_ns()
        rng_pred = np.random.default_rng(pred_seed)
        time, true_trajectory = get_trajectory_simple(
            int(1e7), 0.0, dt, true_drift_func, true_diffu_func, rng_pred
        )
        ### reset the rng
        rng_pred = np.random.default_rng(pred_seed)
        time, found_trajectory = get_trajectory_simple(
            int(1e7), 0.0, dt, func_drift, func_diffusion, rng_pred
        )

        # %%
        fig_path_2 = output_path / "figs"
        fig_path_2.mkdir(511, True, True)
        fig, ax = plt.subplots()
        ax.plot(time[::10], true_trajectory[::10], alpha=1.0, label="True")
        ax.plot(time[::10], found_trajectory[::10], alpha=0.7, label="Prediction")
        ax.set_xlabel("Time, $t$")
        ax.set_ylabel("Trajectory, $x(t)$")

        fig.savefig(fig_path_2 / "prediction.png")
        plt.show()


HERE = Path.cwd().parent
print(HERE)
model = HERE / "R0.016_m0.5_ep0m5_ep10.1/"
model.mkdir(511, True, True)

path = model
fig_path = model
dt = 1e-3
N_timesteps = int(1e9)
R = 0.016
m = 0.5
ep0 = 1e-5
ep1 = 0.1
seed = time_ns()
N_km = 101
bw = 2e-3

# thing(
#     HERE / "R0.016_m0.5_ep0m5_ep10.1/",
#     HERE / "R0.016_m0.5_ep0m5_ep10.1/",
#     int(1e9),
#     R,
#     0.5,
#     ep0,
#     ep1,
#     False,
#     False,
# )
# thing(
#     HERE / "R0.016_m1.1_ep0m5_ep10.1/",
#     HERE / "R0.016_m1.1_ep0m5_ep10.1/",
#     int(1e9),
#     R,
#     1.1,
#     ep0,
#     ep1,
#     False,
#     False,
# )
# thing(
#     HERE / "R0.016_m0.5_ep0m5_ep10.1_8/",
#     HERE / "R0.016_m0.5_ep0m5_ep10.1_8/",
#     int(1e8),
#     R,
#     0.5,
#     ep0,
#     ep1,
#     False,
#     False,
# )
# thing(
#     HERE / "R0.016_m1.1_ep0m5_ep10.1_8/",
#     HERE / "R0.016_m1.1_ep0m5_ep10.1_8/",
#     int(1e8),
#     R,
#     1.1,
#     ep0,
#     ep1,
#     False,
#     False,
# )
# thing(
#     HERE / "R0.016_m0.5_ep0m5_ep10.1_7/",
#     HERE / "R0.016_m0.5_ep0m5_ep10.1_7/",
#     int(1e7),
#     R,
#     0.5,
#     ep0,
#     ep1,
#     False,
#     False,
# )
# thing(
#     HERE / "R0.016_m1.1_ep0m5_ep10.1_7/",
#     HERE / "R0.016_m1.1_ep0m5_ep10.1_7/",
#     int(1e7),
#     R,
#     1.1,
#     ep0,
#     ep1,
#     False,
#     False,
# )
thing(
    HERE / "R0.016_m0.5_ep0m3_ep10.1/",
    HERE / "R0.016_m0.5_ep0m3_ep10.1/",
    int(1e9),
    R,
    0.5,
    1e-3,
    ep1,
    True,
    True,
)
thing(
    HERE / "R0.016_m1.1_ep0m3_ep10.1/",
    HERE / "R0.016_m1.1_ep0m3_ep10.1/",
    int(1e9),
    R,
    1.1,
    1e-3,
    ep1,
    True,
    True,
)
