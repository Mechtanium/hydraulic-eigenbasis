"""Test cases, namely the faulted section, random permeability fields and displacement fronts."""
import numpy as np
from scipy.optimize import brentq


def fault_section(x0=0.7, x1=0.725, kb=1e-3, gap=0.0, across=16, n=80, lx=2.0, ly=0.8):
    r"""
    Node coordinates and element permeabilities of a section cut by the fault strip ``x0 < x < x1``.

    The mesh has ``across`` elements inside the strip and cells of size ``lx / n`` outside it.
    With ``across=0`` the mesh is uniform, and elements cut by a fault face take the harmonic average

    .. math::

        k_e = \left( \frac{c}{k_b} + 1 - c \right)^{-1}

    where :math:`c` is the covered fraction of the element width and :math:`k_b` the fault
    permeability. The strip is open over the fraction ``gap`` of its length.
    """
    x, y = np.linspace(0, lx, n + 1), np.linspace(0, ly, round(n * ly / lx) + 1)
    if across:
        left, right = round(x0 * n / lx), round((lx - x1) * n / lx)
        x = np.concatenate([np.linspace(0, x0, left, False), np.linspace(x0, x1, across, False), np.linspace(x1, lx, right + 1)])
    cover = np.clip(np.minimum(x[1:], x1) - np.maximum(x[:-1], x0), 0, None) / np.diff(x)
    closed = y[1:] + y[:-1] > 2 * gap * ly
    return x, y, np.where(closed[:, None], 1 / (cover / kb + 1 - cover), 1.0)


def random_permeability(seed, sigma):
    r"""
    Log-normal permeability on 60 by 30 elements of a 2 by 1 section, with a geometric mean of one.

    White noise :math:`g` is smoothed by a periodic Gaussian filter of width :math:`\ell = 0.18`,

    .. math::

        \hat{y}(\boldsymbol{\kappa}) = \hat{g}(\boldsymbol{\kappa})\, e^{-2 \pi^2 \ell^2 |\boldsymbol{\kappa}|^2},
        \qquad
        k_e = \exp\left(\sigma\, \frac{y_e - \bar{y}}{s_y}\right)

    where :math:`\boldsymbol{\kappa}` is the wavenumber in cycles per unit length, and
    :math:`\bar{y}` and :math:`s_y` are the mean and the standard deviation of :math:`y`.
    """
    noise = np.random.default_rng(seed).standard_normal((30, 60))
    kx, ky = np.meshgrid(np.fft.fftfreq(60, 1 / 30), np.fft.fftfreq(30, 1 / 30))
    y = np.fft.ifft2(np.fft.fft2(noise) * np.exp(-2 * (np.pi * 0.18) ** 2 * (kx**2 + ky**2))).real
    return np.exp(sigma * (y - y.mean()) / y.std())


def displacement_front(x, front, ratio):
    r"""
    Buckley-Leverett water saturation for the mobilities :math:`f_w = R S^2` and :math:`f_o = (1 - S)^2`.

    Behind the front at :math:`x_f`, the saturation solves

    .. math::

        \frac{F'(S)}{F'(S_*)} = \frac{x}{x_f},
        \qquad
        F = \frac{f_w}{f_w + f_o},
        \qquad
        S_* = \frac{1}{\sqrt{1 + R}}

    where :math:`S_*` is the shock saturation and :math:`R` the end-point mobility ratio.
    """
    speed = lambda s: 2 * ratio * s * (1 - s) / (ratio * s**2 + (1 - s) ** 2) ** 2
    shock = 1 / np.sqrt(1 + ratio)
    return np.array([brentq(lambda s: speed(s) / speed(shock) - xi / front, shock, 1) if xi < front else 0.0 for xi in x])
