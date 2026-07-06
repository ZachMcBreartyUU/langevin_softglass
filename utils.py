import numpy as np
from numpy.fft import fft, ifft, fftn, fftfreq, ifftn
from typing import Optional


class SteadyFP:
    """
    Solver object for steady-state Fokker-Planck equation

    Initializing this independently avoids having to re-initialize all of the indexing arrays
      for repeated loops with different drift and diffusion

    Jared Callaham (2020)
    """

    def __init__(self, N, dx):
        """
        ndim - number of dimensions
        N - array of ndim ints: grid resolution N[0] x N[1] x ... x N[ndim-1]
        dx - grid spacing (array of floats)
        """

        if isinstance(N, int):
            self.ndim = 1
        else:
            self.ndim = len(N)

        self.N = N
        self.dx = dx

        # Set up indexing matrices for ndim=1, 2
        if self.ndim == 1:
            self.k = 2 * np.pi * fftfreq(self.N, dx)
            self.idx = np.zeros((self.N, self.N), dtype=np.int32)
            for i in range(self.N):
                self.idx[i, :] = i - np.arange(self.N)

        elif self.ndim == 2:
            assert isinstance(self.N, list)
            # Fourier frequencies
            self.k = [2 * np.pi * fftfreq(self.N[i], dx[i]) for i in range(self.ndim)]
            self.idx = np.zeros(
                (2, self.N[0], self.N[1], self.N[0], self.N[1]), dtype=np.int32
            )

            for m in range(self.N[0]):
                for n in range(self.N[1]):
                    self.idx[0, m, n, :, :] = (
                        m - np.tile(np.arange(self.N[0]), [self.N[1], 1]).T
                    )
                    self.idx[1, m, n, :, :] = n - np.tile(
                        np.arange(self.N[1]), [self.N[0], 1]
                    )
        else:
            raise NotImplementedError()

        self.A = None  # Need to initialize with precompute_operator

    def precompute_operator(self, f, a):
        """
        f - array of drift coefficients on domain (ndim x N[0] x N[1] x ... x N[ndim])
        a - array of diffusion coefficients on domain (ndim x N[0] x N[1] x ... x N[ndim])
        NOTE: To generalize to covariate noise, would need to add a dimension to a
        """

        if self.ndim == 1:
            f_hat = self.dx * fftn(f)
            a_hat = self.dx * fftn(a)

            # Set up spectral projection operator
            self.A = np.einsum("i,ij->ij", -1j * self.k, f_hat[self.idx]) + np.einsum(
                "i,ij->ij", -self.k**2, a_hat[self.idx]
            )

        elif self.ndim == 2:
            # Initialize Fourier transformed coefficients
            f_hat = np.zeros(np.append([self.ndim], self.N), dtype=np.complex64)
            a_hat = np.zeros(f_hat.shape, dtype=np.complex64)
            for i in range(self.ndim):
                f_hat[i] = np.prod(self.dx) * fftn(f[i])
                a_hat[i] = np.prod(self.dx) * fftn(a[i])

            self.A = (
                -1j
                * np.einsum(
                    "i,ijkl->ijkl", self.k[0], f_hat[0, self.idx[0], self.idx[1]]
                )
                - 1j
                * np.einsum(
                    "j,ijkl->ijkl", self.k[1], f_hat[1, self.idx[0], self.idx[1]]
                )
                - np.einsum(
                    "i,ijkl->ijkl", self.k[0] ** 2, a_hat[0, self.idx[0], self.idx[1]]
                )
                - np.einsum(
                    "j,ijkl->ijkl", self.k[1] ** 2, a_hat[1, self.idx[0], self.idx[1]]
                )
            )

            self.A = np.reshape(self.A, (np.prod(self.N), np.prod(self.N)))
        else:
            raise NotImplementedError()

    def solve(self, f, a):
        """
        Solve Fokker-Planck equation from input drift coefficients
        """
        self.precompute_operator(f, a)

        q_hat = np.linalg.lstsq(self.A[1:, 1:], -self.A[1:, 0], rcond=1e-6)[0]
        q_hat = np.append([1], q_hat)
        hist = np.abs(ifftn(np.reshape(q_hat, self.N))) / np.prod(self.dx)
        hist /= np.nansum(hist)
        return hist


def ntrapz(I, dx):
    if isinstance(dx, int) or isinstance(dx, float) or len(dx) == 1:
        return np.trapezoid(I, dx=dx, axis=0)
    else:
        return np.trapezoid(ntrapz(I, dx[1:]), dx=dx[0])


def jeffreys_divergence(
    p_in: np.ndarray,
    q_in: np.ndarray,
    dx: float | list[float] = 1.0,
    tol: Optional[float] = None,
):
    if tol is None:
        tol = max(min(p_in[p_in > 0].flatten()), min(q_in[q_in > 0].flatten()))
    q = q_in.copy()
    p = p_in.copy()
    q[q < tol] = tol
    p[p < tol] = tol
    return np.abs(ntrapz(p * np.log(p / q), dx) + ntrapz(q * np.log(q / p), dx))
