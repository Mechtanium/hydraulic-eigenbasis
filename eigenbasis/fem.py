"""Bilinear finite elements, the lowest modes and time integration."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, splu


def assemble(x, y, k, phi):
    r"""
    Stiffness and storage matrices of bilinear elements on the tensor-product mesh ``x`` by ``y``.

    .. math::

        A_{ij} = \int_\Omega k\, \nabla \zeta_i \cdot \nabla \zeta_j \, d\Omega,
        \qquad
        M_{ij} = \int_\Omega \phi\, \zeta_i\, \zeta_j \, d\Omega

    where :math:`\zeta_i` are the shape functions, and the permeability :math:`k` and the porosity
    :math:`\phi` are constant per element. The integrals are exact.
    """
    hx, hy = np.meshgrid(np.diff(x), np.diff(y))
    ramp, step = np.array([[2, 1], [1, 2]]) / 6, np.array([[1, -1], [-1, 1]])
    first = np.arange(x.size * y.size).reshape(y.size, x.size)[:-1, :-1].reshape(-1, 1)
    nodes = first + [0, 1, x.size, x.size + 1]
    where = np.repeat(nodes, 4), np.tile(nodes, 4).ravel()
    A = np.outer(k * hy / hx, np.kron(ramp, step)) + np.outer(k * hx / hy, np.kron(step, ramp))
    M = np.outer(phi * hx * hy, np.kron(ramp, ramp))
    return sp.csr_matrix((A.ravel(), where)), sp.csr_matrix((M.ravel(), where))


def lowest_modes(A, M, n):
    r"""
    The ``n`` lowest eigenpairs of :math:`A \mathbf{v} = \lambda M \mathbf{v}`, orthonormal in :math:`M`.

    Shift-invert Lanczos iteration with the shift :math:`-10^{-4}` and a fixed start vector.
    """
    lam, V = eigsh(A, n, M, sigma=-1e-4, v0=np.random.default_rng(0).standard_normal(A.shape[0]))
    order = np.argsort(lam)
    return lam[order], V[:, order]


def bdf2(A, M, p, dt, times, q=0.0):
    r"""
    Solution of :math:`M \dot{\mathbf{p}} = -A \mathbf{p} + \mathbf{q}` at ``times`` by the scheme

    .. math::

        \left(\tfrac{3}{2} M + \Delta t\, A\right) \mathbf{p}^{n+1}
        = M \left(2 \mathbf{p}^n - \tfrac{1}{2} \mathbf{p}^{n-1}\right) + \Delta t\, \mathbf{q}

    with one implicit Euler step at the start.
    """
    solve, steps, out = splu((1.5 * M + dt * A).tocsc()).solve, [round(t / dt) for t in times], []
    old, p = p, splu((M + dt * A).tocsc()).solve(M @ p + dt * q)
    for n in range(1, steps[-1] + 1):
        if n in steps:
            out.append(p)
        old, p = p, solve(M @ (2 * p - old / 2) + dt * q)
    return np.array(out)
