from typing import Callable

import numpy as np
from scipy.signal import convolve
from scipy.special import factorial
from itertools import product

from kramersmoyal.binning import histogramdd
from kramersmoyal.kernels import silvermans_rule, epanechnikov


def km_given_dx(
    timeseries: np.ndarray,
    grads: np.ndarray,
    bins: str | int | list[int] | np.ndarray | list[np.ndarray] = "default",
    powers: int = 4,
    kernel: Callable = epanechnikov,
    bw: float = None,
    tol: float = 1e-10,
    conv_method: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Minor rewrite of the original to remove some kwargs and have grads input instead of calculated.
    This allows for timeseries with gaps etc.
    """

    # Check finiteness, dimensions, and existence of the time series
    timeseries = np.asarray_chkfinite(timeseries, dtype=float)
    if len(timeseries.shape) == 1:
        timeseries = timeseries.reshape(-1, 1)

    # safety check, if data not in vertical (N, dims)
    assert (
        timeseries.shape[1] < timeseries.shape[0]
    ), "Timeseries seems to be (D, N) shaped, transpose it: Timeseries.T"

    assert len(timeseries.shape) == 2, "Timeseries must be (N, D) shape"
    assert timeseries.shape[0] > 0, "No data in timeseries"

    n, dims = timeseries.shape

    # Check finiteness, dimensions, and existence of the time series
    grads = np.asarray_chkfinite(grads, dtype=float)
    if len(grads.shape) == 1:
        grads = grads.reshape(-1, 1)

    # safety check, if data not in vertical (N, dims)
    assert (
        grads.shape[1] < grads.shape[0]
    ), "Grads seems to be (D, N) shaped, transpose it: Grads.T"

    assert len(grads.shape) == 2, "Grads must be (N, D) shape"
    assert grads.shape[0] > 0, "No data in grads"

    assert grads.shape == timeseries.shape

    # Tranforming powers into right shape
    if isinstance(powers, int):
        # complicated way of obtaing powers in all dimensions
        powers = np.array(
            sorted(product(*(range(powers + 1),) * dims), key=lambda x: (max(x), x))
        )

    powers = np.asarray_chkfinite(powers, dtype=float)
    if len(powers.shape) == 1:
        powers = powers.reshape(-1, 1)

    if not (powers[0] == [0] * dims).all():
        powers = np.array([[0] * dims, *powers])

    assert (powers[0] == [0] * dims).all(), "First power must be zero"
    assert dims == powers.shape[1], "Powers not matching timeseries' dimension"

    # Check and adjust bins
    if isinstance(bins, str):
        if bins == "default":
            bins = [5000] if dims == 1 else bins
            bins = [100] * 2 if dims == 2 else bins
            bins = [25] * 3 if dims == 3 else bins
        assert dims < 4, "If dimension of timeseries > 3, set bins manually"

    if isinstance(bins, int):
        bins = [int(bins ** (1 / dims))] * dims

    if isinstance(bins, (list, tuple)):
        assert all(
            isinstance(ele, (int, np.ndarray)) for ele in bins
        ), "list or tuples of bins must either be ints or arrays"

    # bins = np.asarray_chkfinite(bins, dtype=int)
    assert dims == len(bins), "Bins not matching timeseries' dimension"

    if bw is None:
        bw = silvermans_rule(timeseries)
    elif callable(bw):
        bw = bw(timeseries)
    assert bw > 0.0, "Bandwidth must be > 0"

    # This is where the calculations take place
    kmc, edges = _km(timeseries, grads, bins, powers, kernel, bw, tol, conv_method)

    centers = [edge[:-1] + 0.5 * (edge[1] - edge[0]) for edge in edges]

    return (kmc, centers)


def _km(
    timeseries: np.ndarray,
    grads: np.ndarray,
    bins: np.ndarray,
    powers: np.ndarray,
    kernel: Callable,
    bw: float,
    tol: float,
    conv_method: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Helper function for `km` that does the heavy lifting and actually estimates
    the Kramers─Moyal coefficients from the timeseries.
    """

    def cartesian_product(arrays: np.ndarray):
        # Taken from https://stackoverflow.com/questions/11144513
        la = len(arrays)
        arr = np.empty([len(a) for a in arrays] + [la], dtype=np.float64)
        for i, a in enumerate(np.ix_(*arrays)):
            arr[..., i] = a
        return arr

    # Calculate derivative and the product of its powers
    weights = np.prod(np.power(grads.T, powers[..., None]), axis=1)

    # Get weighted histogram
    hist, edges = histogramdd(timeseries[:-1, ...], bins=bins, weights=weights, bw=bw)

    # Generate centred kernel on larger grid (fft'ed convolutions are circular)
    edges_k = [(e[1] - e[0]) * np.arange(-e.size, e.size + 1) for e in edges]
    kernel_ = kernel(cartesian_product(edges_k), bw=bw)

    # Convolve weighted histogram with kernel and trim it
    kmc = convolve(hist, kernel_[None, ...], mode="same", method=conv_method)

    # Normalise
    mask = np.abs(kmc[0]) < tol
    kmc[0:, mask] = 0.0
    taylors = np.prod(factorial(powers[1:]), axis=1)
    kmc[1:, ~mask] /= taylors[..., None] * kmc[0, ~mask]

    return kmc, edges
