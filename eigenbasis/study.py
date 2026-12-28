"""Mode coupling and reduced models of one random field, for Section 3.5 of the second paper."""
import numpy as np

from eigenbasis.bounds import bound_ratio, off_diagonal_share, relative_coupling
from eigenbasis.cases import mobility_shapes, random_section
from eigenbasis.fem import assemble, lowest_modes
from eigenbasis.reduced import drawdown, galerkin, krylov_basis, m_norm, pod_basis

SWINGS, SIZES, SNAPSHOTS = (0.3, 0.9), (10, 40, 100), np.logspace(-4, 0, 60)
WELLS, OTHER_WELL = ((1.5, 0.5), (1, 0.25), (1.7, 0.8), (0.3, 0.8), (0.6, 0.3)), (0.4, 0.5)


def cosine_modes(x, y, n):
    r"""The ``n`` lowest modes :math:`\cos(a \pi x / 2) \cos(b \pi y)` of the homogeneous section, of unit norm for the porosity 0.2."""
    waves = sorted((a**2 / 4 + b**2, a, b) for a in range(26) for b in range(14))[:n]
    C = np.array([np.outer(np.cos(b * np.pi * y), np.cos(a * np.pi * x / 2)).ravel() for _, a, b in waves]).T
    return C / m_norm(C, assemble(x, y, 1, 0.2)[1])


def field_study(case):
    r"""
    Coupling statistics and reduced-model errors of one field, given by the arguments of ``random_section``.

    The coupling matrices hold the 24 lowest non-constant modes. The arrays of the result have the axes

    - ``share``: mobility shape, swing (0, 0.3 and 0.9), basis (weighted and cosine),
    - ``coupling``, ``remainder`` and ``epsilon``, for the bounds (17) and (18): mobility shape, swing,
    - ``errors``: well, swing (0.3 and 0.9), size of the basis, basis (weighted and cosine), time,
    - ``pod_errors``: swing, size of the basis, snapshots (another and the same scenario), time,

    with the times 0.01, 0.1, 1 and :math:`\tau_1`. The 60 by 30 mesh covers all mobility shapes and
    wells, and the other meshes cover the front of Figure 5 and the first well. ``trapped`` counts the
    modes with more than half of their storage norm in the fault, and ``tight`` is the mean share of
    the modes 1 to 8 in the tenth of the elements of lowest permeability.
    """
    x, y, k, phi = random_section(*case)
    A, M = assemble(x, y, k, phi)
    lam, V = lowest_modes(A, M, max(SIZES))
    C, low, base = cosine_modes(x, y, max(SIZES)), slice(1, 25), k.shape == (30, 60)
    stiffness = lambda f: assemble(x, y, k * f, phi)[0]
    share_in = lambda part, U: (m_norm(U, assemble(x, y, 1, phi * part)[1]) / m_norm(U, M)) ** 2
    fault = abs(x[1:] + x[:-1] - 79 / 30) < 1 / 30
    out = dict(contrast=k.max() / k.min(), tau=1 / lam[1], trapped=np.sum(share_in(fault, V[:, low]) > 0.5))

    shapes = mobility_shapes(x, y)[: 5 if base else 1]
    share, coupling, remainder, epsilon = np.zeros((len(shapes), 3, 2)), *np.zeros((3, len(shapes), 3))
    for at in np.ndindex(coupling.shape):
        f = 1 + (0, *SWINGS)[at[1]] * shapes[at[0]]
        K = stiffness(f)
        B, B_cosine = (U.T @ (K @ U) for U in (V[:, low], C[:, low]))
        share[at], epsilon[at] = [off_diagonal_share(B), off_diagonal_share(B_cosine)], np.ptp(f) / (f.max() + f.min())
        coupling[at] = (relative_coupling(B) - np.eye(24)).max()
        remainder[at] = bound_ratio(B, lam[low], f, (f.max() + f.min()) / 2).max() if at[1] else 0
    out |= dict(share=share, coupling=coupling, remainder=remainder, epsilon=epsilon)

    node = lambda p: abs(y - p[1]).argmin() * x.size + abs(x - p[0]).argmin()
    times, wells = np.array([0.01, 0.1, 1, out["tau"]]), WELLS[: 5 if base else 1]
    model = lambda U, K, w, t: drawdown(*galerkin(U, K, M), w, t)
    other = model(krylov_basis(A, M, node(OTHER_WELL)), A, node(OTHER_WELL), SNAPSHOTS)
    errors, pod_errors = np.zeros((len(wells), 2, 3, 2, 4)), np.zeros((2, 3, 2, 4))
    for i, a in enumerate(SWINGS):
        K = stiffness(1 + a * shapes[0])
        for j, w in enumerate(map(node, wells)):
            Q = krylov_basis(K, M, w)
            reference = model(Q, K, w, times)
            error = lambda U: m_norm(model(U, K, w, times) - reference, M) / m_norm(reference, M)
            errors[j, i] = [[error(U[:, :n]) for U in (V, C)] for n in SIZES]
            if j == 0:
                snapshots = other, model(Q, K, w, SNAPSHOTS)
                pod = [[pod_basis(S, M, n) for S in snapshots] for n in SIZES]
                pod_errors[i] = [[error(U) for U in pair] for pair in pod]
    out |= dict(errors=errors, pod_errors=pod_errors, pod_vectors=max(U.shape[1] for U in pod[-1]))

    if base:
        U, w, tenth = V[:, :25], node(WELLS[0]), k <= np.quantile(k, 0.1)
        out["tight"] = [share_in(tenth, basis[:, 1:9]).mean() for basis in (V, C)]
        out["residual"] = (np.linalg.norm(A @ V - M @ V * lam, axis=0) / np.linalg.norm(A @ V, axis=0))[low].max()
        out["orthogonality"] = abs(U.T @ (M @ U) - np.eye(25)).max()
        out["diagonal_only"] = []
        for a in (0.1, 0.3, 0.6, 0.9):
            K = stiffness(1 + a * shapes[0])
            full = model(U, K, w, times[:3])
            out["diagonal_only"].append((m_norm(drawdown(np.diag(U.T @ (K @ U)), U, w, times[:3]) - full, M) / m_norm(full, M)).max())
    return out
