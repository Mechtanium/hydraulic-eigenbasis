"""Tables and the five figures of the second paper."""
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown

INK, GREY, RULE, BLUE, ORANGE = "#191919", "#666666", "#bdbdbd", "#257de0", "#f47230"
plt.rcParams.update({
    "axes.titlesize": 9.5, "axes.titlelocation": "left", "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": RULE, "xtick.color": GREY, "ytick.color": GREY,
    "legend.frameon": False, "grid.color": "#ececec", "grid.linewidth": 0.6,
    "figure.constrained_layout.use": True,
})


def table(header, rows):
    """A Markdown table from a header with columns separated by bars and rows of preformatted cells."""
    line = lambda cells: "| " + " | ".join(map(str, cells)) + " |"
    head = header.split("|")
    return Markdown("\n".join([line(head), line(["---"] * len(head)), *map(line, rows)]))


def open_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid()


def section_axes(ax, xticks, yticks):
    ax.set(aspect="equal", xticks=xticks, yticks=yticks)
    ax.tick_params(labelsize=7.5, length=2, pad=1.5)


def colorbar(fig, image, label, size=9, **place):
    bar = fig.colorbar(image, **place)
    bar.set_label(label, fontsize=size, color=GREY)
    bar.ax.tick_params(labelsize=8)


def modes(x, y, spectra, fault):
    """Figure 1, the first three non-constant modes of the shape-alone and the weighted basis."""
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.0))

    def draw(ax, v):
        top = np.abs(v).max()
        ax.pcolormesh(x, y, v, cmap="PuOr_r", vmin=-top, vmax=top, shading="gouraud")
        ax.contour(x, y, v, levels=[0.0], colors=INK, linewidths=0.7)

    for row, (lam, V), name in zip(axs, spectra, ("shape\nalone", "permeability-\nweighted")):
        row[0].set_ylabel(name, fontsize=9.5)
        for m, ax in enumerate(row, 1):
            v = V[:, m].reshape(y.size, x.size) * np.sign(V[0, m])
            draw(ax, v)
            ax.axvspan(*fault, color="#9e9e9e", zorder=3, linewidth=0)
            section_axes(ax, [0, 1, 2], [0, 0.8])
            ax.label_outer()
            ax.set_title(f"mode {m}:  $\\lambda_{m}$ = {lam[m]:.3g}", loc="center")
    zoom = ax.inset_axes([0.56, 0.12, 0.38, 0.76])
    draw(zoom, v)
    for face in fault:
        zoom.axvline(face, color="#9e9e9e", lw=1.0)
    zoom.set(xlim=(fault[0] - 0.0125, fault[1] + 0.0125), yticks=[])
    zoom.tick_params(labelsize=6.5, pad=1.0, direction="in")
    zoom.spines[:].set_color(GREY)


def leakage(x, y, pressure, fault, t, means, one_mode, lam1):
    """Figure 2, the pressure at four times and the mean pressures of the two compartments."""
    fig = plt.figure(figsize=(7.2, 4.0))
    grid = fig.add_gridspec(2, 4, height_ratios=[0.62, 1.4])
    top = [fig.add_subplot(grid[0, c]) for c in range(4)]
    for ax, (time, p) in zip(top, pressure.items()):
        image = ax.pcolormesh(x, y, p.reshape(y.size, x.size), cmap="Blues", vmin=0, vmax=1, shading="gouraud")
        ax.axvspan(*fault, color="#9e9e9e", zorder=3, linewidth=0)
        section_axes(ax, [0, 1, 2], [0, 0.8] if ax is top[0] else [])
        ax.set_title(f"t = {time:g}", loc="center")
    colorbar(fig, image, "pressure", ax=top, pad=0.01)
    ax = fig.add_subplot(grid[1, :])
    open_axes(ax)
    for ax_, letter, height in (top[0], "a", 1.18), (ax, "b", 1.02):
        ax_.text(0, height, f"({letter})", transform=ax_.transAxes, va="bottom", fontsize=10.5, fontweight="bold")
    ax.axvline(1 / lam1, color=RULE, lw=1)
    labels = "slowest mode alone, $e^{-\\lambda_1 t}$", None
    for curve, label in zip(one_mode, labels):
        ax.plot(t, curve, color=INK, lw=1.2, ls=(0, (3, 3)), zorder=4, label=label)
    for curve, color, side in zip(means, (BLUE, ORANGE), ("left", "right")):
        ax.plot(t, curve, color=color, lw=2, label=f"mean, {side} compartment")
    ax.text(1.07 / lam1, 0.93, r"$t = 1/\lambda_1$", color=GREY, fontsize=9, va="top")
    ax.text(t[0] * 1.15, means[0][0] - 0.035, "left", fontsize=9, va="top")
    ax.text(t[0] * 1.15, means[1][0] + 0.03, "right", fontsize=9, va="bottom")
    ax.set(xscale="log", ylim=(-0.03, 1.03), xlabel=r"time $t$ in units of $\mu c_t$ (log scale)", ylabel="mean pressure")
    ax.legend()


def spectrum(shape, weighted, bound):
    """Figure 3, the twelve lowest non-zero eigenvalues and the fault bound."""
    ax = plt.figure(figsize=(7.2, 3.0)).add_subplot()
    open_axes(ax)
    m = np.arange(1, 13)
    ax.axhline(bound, color=GREY, lw=1.0, ls=(0, (4, 3)))
    ax.plot(m - 0.13, shape, "o", color=BLUE, ms=7, mec="white", mew=1.2, label="shape alone")
    ax.plot(m + 0.13, weighted, "D", color=ORANGE, ms=7, mec="white", mew=1.2, label="permeability-weighted")
    ax.text(12.6, bound * 1.25, f"fault bound = {bound:.4f}", color=GREY, fontsize=9, ha="right", va="bottom")
    ax.text(1.35, shape[0], f"{shape[0]:.2f}", fontsize=9, va="center")
    ax.text(7.5, 9.2, "weighted modes inside the fault", fontsize=9, ha="center", va="top")
    ax.text(1.35, weighted[0] * 0.78, f"{weighted[0]:.4f}", fontsize=9, va="top")
    ax.set(yscale="log", xticks=m, xlim=(0.4, 12.7), ylim=(0.04, 150), xlabel="mode number $m$", ylabel=r"eigenvalue $\lambda_m$ (log scale)")
    ax.legend()


def ladders(boxes):
    """Figure 4, the eigenvalues of a thin and a thick box with the two-term estimate of the plan modes."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
    titles = "(a)  thin, isotropic: $L/H$ = 100, $k_z = k_x$", "(b)  thick, anisotropic: $L/H$ = 11, $k_z = 0.1\\,k_x$"
    for ax, (lam, depth), title, size in zip(axs, boxes, titles, ((3.2, 8), (6, 7))):
        open_axes(ax)
        number, first = np.arange(1, lam.size + 1), np.argmax(depth)
        ax.plot(number[~depth], lam[~depth], "o", color=BLUE, ms=size[0], mec="none", zorder=3, label="varies across the plan only")
        ax.plot(number[depth], lam[depth], "D", color=ORANGE, ms=size[1], mec="white", mew=0.8, zorder=5, label="varies with depth")
        level = np.geomspace(1, lam[-1], 200)
        ax.plot(np.pi / 4 * level + np.sqrt(level), level, color=GREY, lw=1.0, ls=(0, (4, 3)), label="two-term estimate, plan modes only")
        ax.axvline(first + 1, color=RULE, lw=1)
        note = f"first depth mode:\nnumber {first + 1:,}"
        if ax is axs[0]:
            ax.annotate(note, (first + 1, lam[first]), (first * 0.55, 8), ha="right", va="center", fontsize=9,
                        arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9, shrinkB=6, connectionstyle="arc3,rad=0.25"))
        else:
            ax.text((first + 1) * 0.9, lam[-1] * 0.95, note, fontsize=9, ha="right", va="top", bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5))
        ax.set(xscale="log", yscale="log", xlabel="mode number from the first\nnon-constant mode (log scale)")
        ax.set_title(title, fontsize=9)
    axs[0].set_ylabel(r"$\lambda \,/\, \lambda_{\mathrm{plan},1}$ (log scale)")
    fig.legend(*axs[1].get_legend_handles_labels(), loc="outside upper center", ncols=3, fontsize=8.5, columnspacing=1.8, handletextpad=0.5)


def front_coupling(x, y, k, swings, shares, shown, matrices):
    """Figure 5, the permeability field, the normalized coupling in two bases and its growth with the swing."""
    fig = plt.figure(figsize=(7.2, 5.4))
    grid = fig.add_gridspec(2, 3, width_ratios=[1.55, 1, 1], height_ratios=[1, 0.95])
    ax = fig.add_subplot(grid[0, 0])
    image = ax.pcolormesh(x, y, np.log10(k), cmap="Oranges")
    ax.axvline(0.8, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(0.84, 0.95, "mobility front", fontsize=8.5, va="top", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    section_axes(ax, [0, 1, 2], [0, 1])
    ax.set_title("(a)  the heterogeneous section", fontsize=9)
    colorbar(fig, image, r"$\log_{10}$ permeability", 8.5, orientation="horizontal", fraction=0.07, pad=0.08)
    maps = [fig.add_subplot(grid[0, c]) for c in (1, 2)]
    ticks = [0, 11, 23], ["1", "12", "24"]
    at = int(np.argmin(abs(swings - shown)))
    for ax, matrix, share, name in zip(maps, matrices, shares, ("(b)  shape-alone basis", "(c)  weighted basis")):
        image = ax.imshow(matrix, cmap="Blues", vmin=0)
        ax.set_title(f"{name}\n{share[at]:.0%} off the diagonal", fontsize=9)
        ax.set_xticks(*ticks)
        ax.set_yticks(*ticks)
        ax.set_xlabel("mode $m'$", fontsize=9)
    maps[0].set_ylabel("mode $m$", fontsize=9)
    colorbar(fig, image, "normalized coupling", 8.5, ax=maps, fraction=0.04, pad=0.02)
    ax = fig.add_subplot(grid[1, :])
    open_axes(ax)
    for share, style, color, name in zip(shares, ("o-", "D-"), (BLUE, ORANGE), ("shape-alone", "permeability-weighted")):
        ax.plot(swings, share, style, color=color, lw=2, ms=5, mec="white", mew=0.8, zorder=3, label=f"{name} basis")
    ax.axvline(shown, color=RULE, lw=1)
    ax.text(shown + 0.012, 0.03, "panels (b) and (c)", color=GREY, fontsize=8.5, va="bottom")
    ax.text(0.6, shares[0][12] + 0.03, "shape alone", fontsize=9, ha="center", va="bottom")
    ax.text(0.59, shares[1][12] + 0.03, "permeability-weighted", fontsize=9, ha="right", va="bottom")
    ax.set(xlabel=r"swing $a$ of the mobility across the front, $f = 1 + a\,\tanh\left((x - 0.8)/0.06\right)$", ylabel="off-diagonal share",
           ylim=(0, np.max(shares) * 1.12), title="(d)  coupling against the size of the mobility swing")
    ax.legend()
