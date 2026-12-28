"""Fault bound, exact eigenvalues of layered media, plan-mode counts and mode coupling."""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq


def fault_bound(x0, x1, kb, lx=2.0):
    r"""
    Two-tank rate and upper bound of :math:`\lambda_1` for a sealing strip of unit porosity.

    .. math::

        \lambda_1 \le \frac{T \chi}{1 - S_b \chi / 6},
        \qquad
        \chi = \frac{1}{V_1} + \frac{1}{V_2}

    where :math:`T` is the transmissibility and :math:`S_b` the pore volume of the strip, and
    :math:`V_1` and :math:`V_2` are the pore volumes of the two sides, with half of the strip each.
    """
    d = x1 - x0
    chi = 1 / (x0 + d / 2) + 1 / (lx - x1 + d / 2)
    return kb / d * chi, kb / d * chi / (1 - d * chi / 6)


def end_flux(lam, q2, layers):
    r"""
    End flux of the solution of :math:`-(k Z')' + k q^2 Z = \lambda Z` with zero flux at its start.

    The layers are pairs of thickness and permeability, and the roots in :math:`\lambda` are the
    eigenvalues of the column with no flow at both ends.
    """
    value, flux = 1.0, 0.0
    for d, k in layers:
        s = np.sqrt(lam / k - q2 + 0j) + 1e-14
        c, sn = np.cos(s * d), np.sin(s * d)
        value, flux = (c * value + sn * flux / (k * s)).real, (c * flux - k * s * sn * value).real
    return flux


def column_eigenvalues(q2, layers, top):
    """Ascending non-zero eigenvalues below ``top`` of the column problem of ``end_flux``."""
    grid = np.linspace(1e-6 * top, top, 20001)
    flux = end_flux(grid, q2, layers)
    return [brentq(end_flux, grid[i], grid[i + 1], (q2, layers)) for i in np.flatnonzero(flux[1:] * flux[:-1] < 0)]


def box_ladder(rho, top):
    r"""
    Eigenvalues :math:`n_x^2 + n_y^2 + \varrho\, n_z^2 \le` ``top`` of a square box, and a flag of the depth modes.

    The unit is the first plan eigenvalue, and a depth mode precedes the plan modes of equal eigenvalue.
    """
    nx, ny, nz = np.indices([int(top**0.5) + 1] * 2 + [int((top / rho) ** 0.5) + 1]).reshape(3, -1)[:, 1:]
    lam = nx**2 + ny**2 + rho * nz**2
    order = np.lexsort((nz == 0, lam))[: np.sum(lam <= top)]
    return lam[order], nz[order] > 0


def chain(n, t=1.0):
    """Two-point flux matrix of ``n`` cells in a row with the transmissibilities ``t`` between them."""
    step = np.diff(np.eye(n), axis=0)
    return step.T * t @ step


def depth_share(q2, dz, k, n=200):
    r"""
    Share of the squared norm of a plan mode of a layered box apart from its depth average.

    The mode is the lowest one of the column problem of ``end_flux`` at the squared wavenumber
    :math:`q^2`, here with ``n`` finite-volume cells per layer.
    """
    h, k = np.repeat(dz / n, n), np.repeat(k, n)
    half = h / (2 * k)
    Z = eigh(chain(h.size, 1 / (half[1:] + half[:-1])) + np.diag(q2 * k * h), np.diag(h), subset_by_index=[0, 0])[1][:, 0]
    return 1 - (h @ Z) ** 2 / h.sum()


def layered_radius(dz, k, width):
    r"""
    The squared radius :math:`r^2`, such that plan modes with :math:`n_x^2 + n_y^2 < r^2` precede the first depth mode.

    The lowest column eigenvalue at :math:`q^2 = \pi^2 r^2 / L^2` equals the first depth eigenvalue.
    """
    layers = list(zip(dz, k))
    depth = column_eigenvalues(0, layers, 1.01 * np.max(k) * (np.pi / np.sum(dz)) ** 2)[0]
    return brentq(lambda q2: end_flux(depth, q2, layers), depth / np.max(k), depth / np.min(k)) * (width / np.pi) ** 2


def first_depth_mode(dz, k, width, n=10):
    """Number of the first depth mode of a two-point flux grid with ``n`` by ``n`` cells per layer."""
    area, half = (width / n) ** 2, dz / (2 * k)
    plan = np.kron(chain(n), np.eye(n)) + np.kron(np.eye(n), chain(n))
    T = np.kron(np.diag(k * dz), plan) + np.kron(chain(dz.size, area / (half[1:] + half[:-1])), np.eye(n * n))
    V = eigh(T, np.kron(np.diag(area * dz), np.eye(n * n)))[1].reshape(dz.size, n * n, -1)
    mean = np.average(V, axis=0, weights=dz)
    share = 1 - (mean**2).sum(0) * dz.sum() / np.einsum("i,ijm->m", dz, V**2)          # norm outside the column means
    return int(np.argmax(share > 0.5))


def off_diagonal_share(B):
    """Frobenius norm of the off-diagonal part of a matrix relative to that of the matrix."""
    return np.linalg.norm(B - np.diag(np.diag(B))) / np.linalg.norm(B)


def relative_coupling(B):
    r"""The normalized entries :math:`|B_{mm'}| / \sqrt{B_{mm} B_{m'm'}}` of a coupling matrix."""
    return np.abs(B) / np.sqrt(np.outer(np.diag(B), np.diag(B)))


def bound_ratio(B, lam, f, constant):
    r"""
    Entries of the remainder :math:`B - \bar{f} \Lambda` of a mobility ``f`` relative to their bound.

    .. math::

        \frac{|B_{mm'} - \bar{f} \lambda_m \delta_{mm'}|}{\lVert f - \bar{f} \rVert_\infty \sqrt{\lambda_m \lambda_{m'}}} \le 1

    where :math:`\bar{f}` is the given ``constant``.
    """
    return np.abs(B - constant * np.diag(lam)) / (np.abs(f - constant).max() * np.sqrt(np.outer(lam, lam)))
