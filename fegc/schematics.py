#!/usr/bin/env python3
"""Three-dimensional schematic of the duct flows (rectangle, circle, equilateral triangle):
cross-section plate coloured and contoured with the base-flow speed u(y,z), the same u(y,z) drawn as a surface
ahead of the duct, the duct outline, coordinate triad, no-slip walls and the pressure-gradient arrow."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from .plotstyle import set_style, autocrop
from .rectangular import series_fields
from .paths import FIG_DIR

OUT = FIG_DIR
H3 = np.sqrt(3.0) / 2.0
# pastel map: grey-blue (wall) -> lavender -> rose -> sand -> yellow-green (centre)
CM = LinearSegmentedColormap.from_list("duct", ["#7f8f9c", "#9f98c9", "#c9a0c4", "#e8b3a0", "#eccf8a", "#c9d98f"])


def grid_rect(beta=2.0, n=120, sc=0.8):
    y = np.linspace(-beta, beta, 2 * n + 1)
    z = np.linspace(-1, 1, n + 1)
    Y, Z = np.meshgrid(y, z)
    u, _, _ = series_fields(Z.ravel(), Y.ravel(), 1.0, beta, 60)
    u = np.abs(u).reshape(Y.shape)
    return sc * Y, sc * Z, u / u.max()


def grid_circle(n=110):
    r = np.linspace(0, 1, n + 1)
    th = np.linspace(0, 2 * np.pi, 2 * n + 1)
    R, T = np.meshgrid(r, th)
    return R * np.cos(T), R * np.sin(T), 1 - R**2


def grid_tri(n=140):
    """equilateral triangle of side 2 (apex up), centred vertically"""
    s = np.linspace(0, 1, n + 1)          # 0 at the apex, 1 at the base
    t = np.linspace(-1, 1, 2 * n + 1)
    S, T = np.meshgrid(s, t)
    Y = T * S                             # half width S (side = 2)
    Hh = np.sqrt(3.0)
    Z = Hh * (1 - S) - Hh / 2
    zz = Hh * S                           # distance from the apex
    u = (Hh - zz) * np.clip(zz**2 - 3 * Y**2, 0, None)
    return Y, Z, u / u.max()


def shade(u, levels, w):
    """RGBA face colours with black iso-lines of u (width w in grid cells)"""
    col = CM(u)
    col[..., 3] = 0.94
    g = np.hypot(np.gradient(u, axis=0), np.gradient(u, axis=1)) + 1e-12
    near = np.min(np.abs(u[..., None] - np.asarray(levels)), axis=-1)
    col[near / g < w] = (0, 0, 0, 1)
    return col


def draw_panel(ax, Y, Z, u, kind, title):
    levels = np.linspace(0.1, 0.9, 9)
    ymax, zmax = np.max(np.abs(Y)), np.max(np.abs(Z))
    L, sx = 3.0, 1.25
    cols = shade(u, levels, 0.62)
    ax.plot_surface(np.zeros_like(Y), Y, Z, facecolors=cols, shade=False, rstride=1, cstride=1,
                    linewidth=0, antialiased=False)
    ax.plot_surface(L + sx * u, Y, Z, facecolors=cols, shade=False, rstride=1, cstride=1,
                    linewidth=0, antialiased=False)
    if kind == "rect":
        P = np.array([[-ymax, -zmax], [ymax, -zmax], [ymax, zmax], [-ymax, zmax], [-ymax, -zmax]])
    elif kind == "circle":
        th = np.linspace(0, 2 * np.pi, 200); P = np.c_[np.cos(th), np.sin(th)]
    else:
        Hh = np.sqrt(3.0)
        P = np.array([[-1, -Hh / 2], [1, -Hh / 2], [0, Hh / 2], [-1, -Hh / 2]])
    for x in (0, L):
        ax.plot(np.full(len(P), x), P[:, 0], P[:, 1], "k", lw=2.2)
    if kind == "circle":
        for a in (np.pi / 2, 3 * np.pi / 2, 0, np.pi):
            ax.plot([0, L], [np.cos(a)] * 2, [np.sin(a)] * 2, "k", lw=1.3)
    else:
        for c in P[:-1]:
            ax.plot([0, L], [c[0], c[0]], [c[1], c[1]], "k", lw=1.6)
    zc = 0.0
    ax.plot([0.25 * L, L + sx + 0.9], [0, 0], [zc, zc], "k", lw=1.2)
    ax.quiver(L + sx + 0.45, 0, zc, 0.6, 0, 0, color="k", lw=1.4, arrow_length_ratio=0.35)
    ax.text(L + sx + 1.25, 0, zc, r"$-d\hat{p}/dx$", ha="left", va="center", fontsize=11)
    triad = (zc,)
    if kind == "rect":
        for (yy, zz, s, ha, va) in ((ymax, zmax, r"$(a,b)$", "left", "bottom"), (-ymax, zmax, r"$(-a,b)$", "right", "bottom"),
                                    (ymax, -zmax, r"$(a,-b)$", "left", "top"), (-ymax, -zmax, r"$(-a,-b)$", "right", "top")):
            ax.text(0, yy, zz, s, ha=ha, va=va, fontsize=10)
    elif kind == "circle":
        ax.plot([0, 0], [0, np.cos(np.pi / 4)], [0, np.sin(np.pi / 4)], "k", lw=0.9)
        ax.text(0, 0.62, 0.62, r"$R$", fontsize=11)
    else:
        Hh = np.sqrt(3.0)
        ax.text(0, 0, -Hh / 2 - 0.1, r"$a$", ha="center", va="top", fontsize=11)
        ax.plot([0, 0], [0.0, 0.0], [-Hh / 2, Hh / 2], "k", lw=0.8, ls=":")
        ax.text(0, 0.12, Hh / 2 - 0.05, r"$h$", fontsize=11)
    zb = -zmax - 0.2
    ax.text(0.5 * L, -ymax - 0.45, -zmax - 0.1, "no-slip walls", ha="center", va="top", fontsize=10)
    ax.text(L + 0.45 * sx, 0, zb - 0.1, r"$u(y,z)$", ha="center", va="top", fontsize=11)
    ax.set_xlim(-0.9, L + sx + 1.9)
    ax.set_ylim(-2.4, 2.4)
    ax.set_zlim(-1.5, 1.3)
    ax.set_box_aspect((L + sx + 2.3, 4.8, 3.1), zoom=1.4)
    ax.view_init(elev=19, azim=-42)
    ax.set_axis_off()
    from mpl_toolkits.mplot3d import proj3d
    P = ax.get_proj()
    def pr(p):
        x2, y2, _ = proj3d.proj_transform(p[0], p[1], p[2], P)
        return x2, y2
    o = (0.03, 0.0, zc)
    for vec, col, lab, off in (((0.9, 0, 0), "k", r"$x$", (0.012, -0.02)), ((0, 0.9, 0), "#2b2bff", r"$y$", (0.012, 0.0)),
                               ((0, 0, 0.7), "#d01010", r"$z$", (0.0, 0.012))):
        p1 = (o[0] + vec[0], o[1] + vec[1], o[2] + vec[2])
        ax.annotate("", xy=pr(p1), xytext=pr(o), xycoords="data", textcoords="data", zorder=100,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8, mutation_scale=11, shrinkA=0, shrinkB=0))
        q = pr((p1[0] + 0.12 * vec[0] / 0.9, p1[1] + 0.12 * vec[1] / 0.9, p1[2] + 0.12 * vec[2] / 0.7))
        ax.text2D(0, 0, "", transform=ax.transAxes)
        ax.annotate(lab, xy=q, xycoords="data", fontsize=11, ha="center", va="center", zorder=100)
    ax.set_title(title, y=1.0, fontsize=11)


def schematics():
    set_style(10)
    fig = plt.figure(figsize=(14.5, 4.2))
    for i, (kind, grid, title) in enumerate((("rect", grid_rect(), "(a) rectangular duct"),
                                              ("circle", grid_circle(), "(b) circular pipe"),
                                              ("tri", grid_tri(), "(c) equilateral triangular duct"))):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        Y, Z, u = grid
        draw_panel(ax, Y, Z, u, kind, title)
    fig.subplots_adjust(left=0.10, right=1.0, top=1.0, bottom=0.0, wspace=-0.05)
    fig.savefig(os.path.join(OUT, "duct_schematics.png"), dpi=250, bbox_inches="tight")
    autocrop(os.path.join(OUT, "duct_schematics.png"))
    plt.close(fig)


if __name__ == "__main__":
    schematics()
    print("ok")
