"""Reduced models of a well in a given basis."""
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import splu
from scipy.special import exprel


def drawdown(lam, V, w, times):
    r"""
    Drawdown of a unit-rate well at node ``w`` from decoupled modes, with one column per time.

    .. math::

        \mathbf{s}(t) = \sum_m \mathbf{v}_m\, v_{m,w}\, \frac{1 - e^{-\lambda_m t}}{\lambda_m}

    where the constant mode with :math:`\lambda_0 = 0` contributes its limit :math:`\mathbf{v}_0 v_{0,w}\, t`.
    """
    return V @ (V[w][:, None] * times * exprel(-np.outer(lam, times)))


def galerkin(V, K, M):
    """Eigenvalues and modes of the pencil (K, M) projected onto the span of the columns of ``V``."""
    lam, W = eigh(V.T @ (K @ V), V.T @ (M @ V))
    return lam, V @ W


def krylov_basis(K, M, w, shifts=10.0 ** np.arange(-4, 3), steps=22):
    r"""
    Rational Krylov basis of a well at node ``w``, orthonormal in ``M``, for a reference in place of all modes.

    The basis spans the constant vector and :math:`\bigl[(M + s K)^{-1} M\bigr]^j (M + s K)^{-1} \mathbf{e}_w`
    for the ``shifts`` :math:`s` and the powers :math:`j` below ``steps``.
    """
    Q, m = np.zeros((1 + shifts.size * steps, M.shape[0])), 1
    Q[0] = 1 / np.sqrt(M.sum())
    for s in shifts:
        solve = splu((M + s * K).tocsc()).solve
        v = solve(np.eye(1, M.shape[0], w)[0])
        for _ in range(steps):
            for _ in range(2):
                v = v - Q[:m] @ (M @ v) @ Q[:m]
            Q[m] = v / np.sqrt(v @ (M @ v))
            v, m = solve(M @ Q[m]), m + 1
    return Q.T


def pod_basis(S, M, n):
    """The constant vector and the ``n - 1`` leading modes of the snapshots ``S``, orthonormal in ``M``."""
    e = np.ones(len(S)) / np.sqrt(M.sum())
    S = S - np.outer(e, e @ (M @ S))
    s2, U = eigh(S.T @ (M @ S))
    keep = np.flatnonzero(s2 > 1e-14 * s2[-1])[::-1][: n - 1]
    return np.column_stack([e, S @ U[:, keep] / np.sqrt(s2[keep])])


def m_norm(v, M):
    r"""The storage norm :math:`(\mathbf{v}^\top M \mathbf{v})^{1/2}` of the columns of ``v``."""
    return np.sqrt((v * (M @ v)).sum(0))
