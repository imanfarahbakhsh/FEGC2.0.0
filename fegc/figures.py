"""
Figures of the duct paper (one style, Times-type font, final printed size).

Usage:  python -m fegc.figures [maps] [pipe] [tri] [focus] [3d] [sch]     (no argument = all)

All files are written to output/figures:

  duct_schematics.png       Fig. 2  cross-sections, coordinates and base-flow surface u(y,z)       [sch]
  K_3D.png                  Fig. 3  3D surfaces of K/K_max (rectangles, pipe, triangle)            [3d]
  K_maps.png                Fig. 4  rectangular duct, K/K_max maps for beta = 1, 2, 4, 10          [maps]
  focus_location.png        Fig. 5  z_Kmax/b versus beta with the Hanks-Ruo loci                   [focus]
  K_pipe.png                Fig. 7  circular pipe: map, radial profiles, K_max(Re)                 [pipe]
  K_triangle_summary.png    Fig. 8  equilateral triangle: map, altitude profile, K_max(Re)         [tri]

(Fig. 6 is produced by scripts/fig06_wang_comparison.py.)

Style: maxima = small open circles; K/K_max = 0.9 (dashed) and 0.99 (solid) = black lines.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.tri import Triangulation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from .rectangular import series_fields, primary_max
from .plotstyle import set_style, autocrop
from .paths import FIG_DIR

OUT = FIG_DIR
set_style(10)
CMAP = "plasma"
PL = plt.get_cmap(CMAP)
LEV = np.linspace(0, 1, 21)
ISO = dict(levels=[0.9, 0.99], colors="k", linewidths=0.7, linestyles=["--", "-"])
H3 = np.sqrt(3.0) / 2.0
IN = 1.0 / 25.4


def foci_marks(ax, pts):
    for x, y in pts:
        ax.plot([x], [y], "o", mfc="none", mec="k", ms=4.5, mew=0.9)


# ----------------------------------------------------------------- rectangular
def K_rect(beta, ny, nz, N=600, chunk=4000):
    y = np.linspace(-beta, beta, ny)
    z = np.linspace(-1, 1, nz)
    Y, Z = np.meshgrid(y, z)
    yy, zz = Y.ravel(), Z.ravel()
    K = np.empty(yy.size)
    for i in range(0, yy.size, chunk):
        u, uz, uy = series_fields(zz[i:i + chunk], yy[i:i + chunk], 1.0, beta, N)
        K[i:i + chunk] = np.abs(u) * np.hypot(uy, uz)
    return y / beta, z / beta, K.reshape(Y.shape)


def rect_data(beta, ny=601, nz=None):
    zb, Ka = primary_max(beta)
    Kmax = Ka * beta**3
    if nz is None:
        nz = max(121, int(round(600 / beta)) + 1)
    ya, za, K = K_rect(beta, ny, nz)
    Kn = np.clip(K / Kmax, 0, 1)
    zf = zb / beta
    if beta == 1:
        pts = [(0, zf), (0, -zf), (zf, 0), (-zf, 0)]
    else:
        pts = [(0, zf), (0, -zf)]
        row = Kn[nz // 2]
        j = np.argmax(row[ny // 2 + 5:]) + ny // 2 + 5
        pts += [(ya[j], 0), (-ya[j], 0)]
    return ya, za, Kn, pts


def maps_figure():
    """one figure, panels beta = 1, 2, 4, 10 with the same plot width, colour bar on the right"""
    betas = (1, 2, 4, 10)
    W = 4.9
    left, pw, gap = 0.80, 3.1, 0.40
    hs = [pw / b for b in betas]
    top, bot = 0.30, 0.62
    H = top + sum(hs) + gap * (len(betas) - 1) + bot
    fig = plt.figure(figsize=(W, H))
    y = H - top
    axes = []
    for k, (beta, h) in enumerate(zip(betas, hs)):
        ya, za, Kn, pts = rect_data(beta)
        ax = fig.add_axes([left / W, (y - h) / H, pw / W, h / H])
        cs = ax.contourf(ya, za, Kn, levels=LEV, cmap=CMAP)
        ax.contour(ya, za, Kn, **ISO)
        foci_marks(ax, pts)
        ax.set_aspect("equal")
        ax.set_xlim(-1, 1); ax.set_ylim(-1 / beta, 1 / beta)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        yt = {1: [-1, 0, 1], 2: [-0.5, 0, 0.5], 4: [-0.25, 0.25], 10: [-0.1, 0.1]}[beta]
        ax.set_yticks(yt)
        ax.set_ylabel(r"$z/a$")
        ax.set_title(rf"({'abcd'[k]}) $\beta={beta}$", loc="left", fontsize=10, pad=3)
        if k < len(betas) - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(r"$y/a$")
        axes.append(ax)
        y -= h + gap
    cax = fig.add_axes([(left + pw + 0.18) / W, bot / H, 0.14 / W, (H - top - bot) / H])
    cb = fig.colorbar(cs, cax=cax, ticks=np.linspace(0, 1, 6))
    cb.set_label(r"$K/K_{max}$")
    fig.savefig(os.path.join(OUT, "K_maps.png"))
    plt.close(fig)


# ------------------------------------------------------------------- pipe
def pipe_data(n=401):
    r = np.linspace(0, 1, n)
    th = np.linspace(0, 2 * np.pi, 361)
    R, T = np.meshgrid(r, th)
    cK = 1 / (3 * np.sqrt(3))
    Kn = R * (1 - R**2) / 2 / cK
    return R * np.cos(T), R * np.sin(T), np.clip(Kn, 0, 1)


# ------------------------------------------------------------------ triangle
def tri_Kn(y, z):
    f = (H3 - z) * (z**2 - 3 * y**2)
    fy = -6 * y * (H3 - z)
    fz = -(z**2 - 3 * y**2) + 2 * z * (H3 - z)
    return np.abs(f) * np.hypot(fy, fz) / 12


ZF = (10 + np.sqrt(10)) / 15 * H3
KMAXT = tri_Kn(0, ZF)
CDT = 80 * np.sqrt(3) * KMAXT


def tri_data(n=501):
    yy, zz = np.meshgrid(np.linspace(-.5, .5, n), np.linspace(0, H3, n))
    K = tri_Kn(yy, zz) / KMAXT
    K = np.where(np.abs(yy) <= zz / np.sqrt(3) + 1e-9, np.clip(K, 0, 1), np.nan)
    return yy, H3 - zz, K


def tri_foci():
    cx, cy = 0.0, H3 / 3
    dx, dy = 0.0 - cx, (H3 - ZF) - cy
    r = np.hypot(dx, dy)
    t0 = np.arctan2(dy, dx)
    return [(cx + r * np.cos(t0 + a), cy + r * np.sin(t0 + a)) for a in (0, 2 * np.pi / 3, 4 * np.pi / 3)]


def three_panel(kind):
    """map | profile | amplitude, all three axes with the same height; colour bar as high as the map"""
    W, h = 6.9, 1.75
    top, bot = 0.32, 0.58
    H = top + h + bot
    xl, yl = ((-1.05, 1.05), (-1.05, 1.05)) if kind == "pipe" else ((-0.56, 0.56), (-0.05, H3 + 0.05))
    wa = h * (xl[1] - xl[0]) / (yl[1] - yl[0])
    fig = plt.figure(figsize=(W, H))
    x0 = 0.62
    a = fig.add_axes([x0 / W, bot / H, wa / W, h / H])
    if kind == "pipe":
        X, Y, K = pipe_data()
        th = np.linspace(0, 2 * np.pi, 361)
        c = a.contourf(X, Y, K, levels=LEV, cmap=CMAP)
        a.contour(X, Y, K, **ISO)
        a.plot(np.cos(th), np.sin(th), "k", lw=1.6)
        a.set_xlabel(r"$x/R$"); a.set_ylabel(r"$y/R$")
    else:
        X, Y, K = tri_data()
        c = a.contourf(X, Y, K, levels=LEV, cmap=CMAP)
        a.contour(X, Y, K, **ISO)
        a.plot([-.5, 0, .5, -.5], [0, H3, 0, 0], "k", lw=1.6)
        foci_marks(a, tri_foci())
        a.set_xlabel(r"$y/a$"); a.set_ylabel(r"$z'/a$")
    a.set_xlim(*xl); a.set_ylim(*yl); a.set_aspect("equal")
    a.set_title(r"(a) $K/K_{max}$", fontsize=10, pad=4)
    cax = fig.add_axes([(x0 + wa + 0.10) / W, bot / H, 0.12 / W, h / H])
    cb = fig.colorbar(c, cax=cax, ticks=[0, 0.5, 1])
    rem = W - (x0 + wa + 0.10 + 0.12 + 0.42)
    wb = (rem - 0.62 - 0.62 - 0.08) / 2
    xb = x0 + wa + 0.10 + 0.12 + 0.42 + 0.62
    wbb, wee = (wb, wb) if kind == "pipe" else (1.0, 2 * wb - 1.0)
    b = fig.add_axes([xb / W, bot / H, wbb / W, h / H])
    e = fig.add_axes([(xb + wbb + 0.62) / W, bot / H, wee / W, h / H])
    cu, ck, cr = PL(0.10), PL(0.62), PL(0.42)
    if kind == "pipe":
        cK = 1 / (3 * np.sqrt(3))
        xi = np.linspace(0, 1, 2001)
        b.plot(xi, 1 - xi**2, color=cu, lw=1.5, label=r"$u/U_c$")
        b.plot(xi, xi * (1 - xi**2) / 2 / cK, color=ck, lw=1.5, label=r"$K/K_{max}$")
        b.axvline(3**-.5, ymax=1.0 / 1.75, color=cr, ls=":", lw=1.0)
        b.set_xlabel(r"$r/R$")
        b.set_title("(b) radial profiles", fontsize=10, pad=4)
        Re = np.linspace(0, 3000, 100)
        e.axhspan(380, 404, color=PL(0.78), alpha=0.5, lw=0, label=r"$K_c=380$--$404$")
        e.axvspan(1760, 2300, color=PL(0.45), alpha=0.18, lw=0, label=r"measured $\mathrm{Re}_{D,c}$")
        e.plot(Re, cK * Re, color=cu, lw=1.5, label=r"$K_{max}=0.192\,\mathrm{Re}_D$")
        e.set_xlabel(r"$\mathrm{Re}_D$"); e.set_ylabel(r"$K_{max}$")
        e.set_xlim(0, 3000); e.set_ylim(0, 1000)
        e.legend(frameon=True, framealpha=0.95, edgecolor="none", fontsize=8, loc="upper left", borderpad=0.3, labelspacing=0.3)
        e.set_title("(c) amplitude", fontsize=10, pad=4)
    else:
        s = np.linspace(0, 1, 400)
        z = H3 * (1 - s)
        u = (H3 - z) * z**2
        b.plot(s, u / u.max(), color=cu, lw=1.5, label=r"$u/u_{max}$")
        b.plot(s, tri_Kn(0, z) / KMAXT, color=ck, lw=1.5, label=r"$K/K_{max}$")
        b.axvline(1 - (10 + np.sqrt(10)) / 15, ymax=1.0 / 1.75, color=cr, ls=":", lw=1.0)
        b.set_xlabel(r"distance from wall$/h$")
        b.set_title("(b) profile along an altitude", fontsize=10, pad=4)
        Re = np.linspace(0, 2200, 100)
        e.axhspan(380, 404, color=PL(0.78), alpha=0.5, lw=0, label=r"$K_c=380$--$404$")
        e.axvspan(1250, 1350, color=PL(0.45), alpha=0.18, lw=0, label="$f\\,$Re leaves laminar\nvalue (Cope & Hanks\n1972)")
        e.axvline(1250, color=PL(0.30), ls="--", lw=1.0, label="DNS, turbulence\nsustained (Karniadakis\n1999)")
        e.axvline(1600, color=PL(0.55), ls=":", lw=1.2, label="turbulence observed\n(Cope & Hanks 1972)")
        e.plot(Re, CDT * Re, color=cu, lw=1.5, label=r"$K_{max}=0.294\,\mathrm{Re}_{D_h}$")
        e.set_xlabel(r"$\mathrm{Re}_{D_h}$"); e.set_ylabel(r"$K_{max}$")
        e.set_xlim(0, 2200); e.set_ylim(0, 2700); e.set_yticks(range(0, 2501, 500))
        e.legend(loc="upper left", frameon=True, framealpha=1.0, edgecolor="none", fontsize=6, borderpad=0.3,
                 labelspacing=0.28, handlelength=1.2, handletextpad=0.4, borderaxespad=0.12)
        e.set_title("(c) amplitude", fontsize=10, pad=4)
    # both panels (b): the two entries one below the other, fully inside the axes
    b.set_ylim(0, 1.75)
    b.legend(frameon=False, ncol=1, loc="upper right", fontsize=9, handlelength=1.4, borderaxespad=0.2)
    b.set_xlim(0, 1)
    b.set_ylabel("normalised value")
    fig.canvas.draw()
    for nm, ax_ in (("b", b), ("c/e", e)):
        lg = ax_.get_legend()
        lb, ab = lg.get_window_extent(), ax_.get_window_extent()
        ok = lb.x0 >= ab.x0 and lb.x1 <= ab.x1 and lb.y0 >= ab.y0 and lb.y1 <= ab.y1
        print(kind, nm, "legend inside axes:", ok)
    if kind != "pipe":
        # lowest legend edge in data units must stay above the highest K_max curve value (650) and the band (404)
        lb = e.get_legend().get_window_extent()
        y_low = e.transData.inverted().transform((lb.x0, lb.y0))[1]
        print("legend lower edge at K_max = %.0f (curve max 647, band 404)" % y_low)
    fig.savefig(os.path.join(OUT, "K_pipe.png" if kind == "pipe" else "K_triangle_summary.png"))
    plt.close(fig)



# ------------------------------------------------------------ focus location
# Hanks & Ruo (1966): loci of the maximum of Hanks' parameter, z/b, digitised to three decimals from the published
# results (see data/README.md). Verify against the original publication before reuse.
HANKS_RUO_FOCUS = [(1.0, 0.637), (1.25, 0.612), (1.5, 0.598), (1.75, 0.591), (2.0, 0.586), (2.5, 0.581), (3.0, 0.579)]


def focus_figure():
    """z_Kmax/b versus beta, drawn at its printed size (3.9 in = 0.6 textwidth) in the manuscript font."""
    B = np.r_[np.linspace(1, 2, 21), np.linspace(2.1, 10, 80)]
    zb = np.array([primary_max(b)[0] for b in B])
    fig, ax = plt.subplots(figsize=(3.9, 2.9))
    ax.plot(B, zb, color=PL(0.10), lw=1.5, label="present (converged)")
    ax.axhline(1 / np.sqrt(3), color="k", ls="--", lw=0.9, label=r"plane Poiseuille, $1/\sqrt{3}$")
    d = np.array(HANKS_RUO_FOCUS)
    ax.plot(d[:, 0], d[:, 1], "o", mfc="none", mec=PL(0.62), ms=5.5, mew=1.2, clip_on=False, zorder=5, label="Hanks and Ruo (1966)")
    ax.set_xlabel(r"aspect ratio $\beta=a/b$")
    ax.set_ylabel(r"$z_{K_{max}}/b$")
    ax.set_xlim(1, 10); ax.set_ylim(0.574, 0.64)
    leg = ax.legend(frameon=False, loc="upper right", fontsize=9, handlelength=1.6, borderaxespad=0.4)
    fig.canvas.draw()
    lb, ab = leg.get_window_extent(), ax.get_window_extent()
    print("focus legend inside axes:", lb.x0 >= ab.x0 and lb.x1 <= ab.x1 and lb.y0 >= ab.y0 and lb.y1 <= ab.y1)
    fig.savefig(os.path.join(OUT, "focus_location.png"))
    plt.close(fig)

# -------------------------------------------------------------------- 3D
def visible_lines(X, Y, K, levels, elev, azim, aspect, zlim):
    """contour polylines (x, y, level) of the surface z=K(x,y) with the hidden parts removed (ray test)"""
    from scipy.interpolate import LinearNDInterpolator
    ok = np.isfinite(K)
    F = LinearNDInterpolator(np.c_[X[ok], Y[ok]], K[ok])
    xr = X[ok].max() - X[ok].min(); yr = Y[ok].max() - Y[ok].min(); zr = zlim[1] - zlim[0]
    cam = np.array([np.cos(np.radians(elev)) * np.cos(np.radians(azim)),
                    np.cos(np.radians(elev)) * np.sin(np.radians(azim)), np.sin(np.radians(elev))])
    d = cam * np.array([xr, yr, zr]) / np.array(aspect)          # direction to the camera in data units
    d = d / np.max(np.abs(d[:2])) * max(xr, yr)
    fig2, ax2 = plt.subplots()
    out = []
    for lev in levels:
        for sg in ax2.contour(X, Y, np.nan_to_num(K, nan=-1.0), levels=[lev]).allsegs[0]:
            sg = sg[::2] if len(sg) > 60 else sg
            if len(sg) < 2:
                continue
            hid = np.zeros(len(sg), bool)
            for t in np.linspace(0.004, 1.2, 140):
                Kr = F(sg[:, 0] + d[0] * t, sg[:, 1] + d[1] * t)
                hid |= np.nan_to_num(Kr, nan=-9.0) > lev + d[2] * t + 0.004
            run = []
            for p, h in zip(sg, hid):
                if h:
                    if len(run) > 1:
                        out.append((np.array(run), lev))
                    run = []
                else:
                    run.append(p)
            if len(run) > 1:
                out.append((np.array(run), lev))
    plt.close(fig2)
    return out


def surf_panel(ax, X, Y, K, aspect, title, xt, yt, elev=17, azim=-58):
    """3D surface K/K_max with black level lines on it (hidden parts removed); below it the 2D map with the 0.9/0.99 lines"""
    off = -1.25
    ax.plot_surface(X, Y, K, cmap=CMAP, vmin=0, vmax=1, rstride=2, cstride=2, linewidth=0, antialiased=True)
    for sg, lev in visible_lines(X, Y, K, np.arange(0.1, 1.0, 0.1), elev, azim, aspect, (off, 1.0)):
        ax.plot(sg[:, 0], sg[:, 1], zs=np.full(len(sg), lev + 0.003), zdir="z", color="k", lw=0.55, zorder=10)
    ax.contourf(X, Y, K, zdir="z", offset=off, levels=LEV, cmap=CMAP, vmin=0, vmax=1)
    fig2, ax2 = plt.subplots()
    cs = ax2.contour(X, Y, np.nan_to_num(K, nan=0.0), levels=[0.9, 0.99])
    for segs, ls in zip(cs.allsegs, ("--", "-")):
        for sg in segs:
            ax.plot(sg[:, 0], sg[:, 1], zs=np.full(len(sg), off + 0.005), zdir="z", color="k", lw=0.6, ls=ls, zorder=10)
    plt.close(fig2)
    ax.set_xlim(np.nanmin(X), np.nanmax(X)); ax.set_ylim(np.nanmin(Y), np.nanmax(Y))
    ax.set_zlim(off, 1.0)
    ax.set_box_aspect(aspect)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xticks(xt); ax.set_yticks(yt); ax.set_zticks([0, 0.5, 1])
    ax.set_title(title, fontsize=10, y=0.97)
    ax.tick_params(labelsize=8, pad=-3)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((1, 1, 1, 0))
        a.pane.set_edgecolor("0.75")
    ax.grid(False)


def figure_3d():
    fig = plt.figure(figsize=(6.6, 8.6))
    panels = []
    for beta in (1, 2, 4, 10):
        ya, za, Kn, pts = rect_data(beta, ny=241, nz=int(min(161, max(61, 2.0 / beta / 0.004))) | 1)
        X, Y = np.meshgrid(ya, za)
        asp = {1: (1, 1, 1.0), 2: (1, 0.5, 0.8), 4: (1, 0.3, 0.7), 10: (1, 0.22, 0.65)}[beta]
        yt = [-1 / beta, 0, 1 / beta] if beta > 1 else [-1, 0, 1]
        panels.append((X, Y, Kn, asp, rf"({'abcd'[len(panels)]}) rectangle, $\beta={beta}$",
                       r"$y/a$", r"$z/a$", [-1, 0, 1], [round(v, 2) for v in yt]))
    Xp, Yp, Kp = pipe_data(n=221)
    panels.append((Xp, Yp, Kp, (1, 1, 1.0), r"(e) circular pipe", r"$x/R$", r"$y/R$", [-1, 0, 1], [-1, 0, 1]))
    sg = np.linspace(0, 1, 181); tg = np.linspace(-1, 1, 361)
    Sg, Tg = np.meshgrid(sg, tg)
    Yt, Zt = 0.5 * Tg * Sg, H3 - H3 * Sg
    Kt = np.clip(tri_Kn(Yt, H3 * Sg) / KMAXT, 0, 1)
    panels.append((Yt, Zt, Kt, (1.0, 0.87, 1.0), r"(f) equilateral triangle", r"$y/a$", r"$z'/a$",
                   [-0.5, 0, 0.5], [0, 0.4, 0.8]))
    for i, (X, Y, K, asp, title, xl, yl, xt, yt) in enumerate(panels):
        ax = fig.add_subplot(3, 2, i + 1, projection="3d")
        surf_panel(ax, X, Y, K, asp, title, xt, yt)
        ax.set_xlabel(xl, labelpad=-8, fontsize=9)
        ax.set_ylabel(yl, labelpad=-8, fontsize=9)
        ax.set_zlabel(r"$K/K_{max}$", labelpad=-6, fontsize=9)
    fig.subplots_adjust(left=-0.06, right=1.04, top=0.99, bottom=0.03, wspace=-0.18, hspace=0.0)
    fig.savefig(os.path.join(OUT, "K_3D.png"), dpi=300, bbox_inches="tight")
    autocrop(os.path.join(OUT, "K_3D.png"))
    plt.close(fig)


# -------------------------------------------------------------- schematics
PAST = LinearSegmentedColormap.from_list(
    "pastel", ["#8f9fb8", "#a89bd0", "#e1a3c4", "#f0b27d", "#ead87c", "#cfe08c"])


def _tri_mesh(n=26):
    pts = [(-0.5 + (i + 0.5 * j) / n, H3 * j / n * 1.0) for j in range(n + 1) for i in range(n + 1 - j)]
    # coordinates: base at z'=0 (y in [-.5,.5]), apex at (0,H3)
    P = np.array([((i / n) - 0.5 + 0.5 * (j / n), H3 * j / n) for j in range(n + 1) for i in range(n + 1 - j)])
    return Triangulation(P[:, 0], P[:, 1]), P


def _scene(ax, kind):
    """duct segment as in the template: cross-section face with the contours of u at the back,
    base-flow surface u(y,z) in the middle (u along x), prism edges, coordinate triad, -dp/dx arrow"""
    L0, L1 = 0.0, 1.0                      # face at x=L0; walls plane (u=0) at x=Xw
    Xw, Us, Xe = 0.55, 0.95, 1.65          # surface: x = Xw + Us*u/umax
    ec = dict(color="k", lw=1.5)
    n = 90
    if kind == "rect":
        beta = 2.0
        yy, zz = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1 / beta, 1 / beta, n))
        # exact series is not needed here: product of parabolas -> qualitatively identical shape
        U = (1 - yy**2) * (1 - (beta * zz)**2)
        U = np.clip(U, 0, None)
        Y, Z = yy, zz
        corners = [(-1, -1 / beta), (1, -1 / beta), (1, 1 / beta), (-1, 1 / beta)]
        rim = corners
    elif kind == "circle":
        r = np.linspace(0, 1, 40)
        th = np.linspace(0, 2 * np.pi, 120)
        R, T = np.meshgrid(r, th)
        Y, Z = 0.92 * R * np.cos(T), 0.92 * R * np.sin(T)
        U = 1 - R**2
        th2 = np.linspace(0, 2 * np.pi, 200)
        rim = list(zip(0.92 * np.cos(th2), 0.92 * np.sin(th2)))
    else:
        tri, P = _tri_mesh(28)
        yt = P[:, 0] * 1.5
        zt = (P[:, 1] - H3 / 3) * 1.5
        zap = (H3 - P[:, 1])               # distance from apex as in the analysis
        U = (H3 - zap) * zap**2             # u ~ (h-z) z^2 ... zero at the walls only after the mask; use exact form
        # exact base flow: u ~ (h - z)(z^2 - 3 y^2) with z from the apex
        zz_ = zap
        U = (H3 - zz_) * (zz_**2 - 3 * P[:, 0]**2)
        U = np.clip(U, 0, None)
        Y, Z = yt, zt
        rim = [(-0.75, -H3 / 3 * 1.5), (0.75, -H3 / 3 * 1.5), (0.0, H3 * 2 / 3 * 1.5)]
    Um = U.max()

    def X_of(u):
        return Xw + Us * u / Um

    # ---- face at x = L0 with contours of u
    if kind == "tri":
        tt = Triangulation(Y, Z, tri.triangles)
        tt_cf = ax.tricontourf(tt, U / Um, levels=np.linspace(0, 1, 15), cmap=PAST, zdir="x", offset=L0, alpha=0.92)
        ax.tricontour(tt, U / Um, levels=np.linspace(0.05, 0.95, 12), colors="k", linewidths=0.5, zdir="x", offset=L0)
    else:
        ax.contourf(X_of(0) * 0 + Y * 0 + Y, Z, U / Um, levels=np.linspace(0, 1, 15), cmap=PAST, zdir="x", offset=L0, alpha=0.92)
        ax.contour(Y, Z, U / Um, levels=np.linspace(0.05, 0.95, 12), colors="k", linewidths=0.5, zdir="x", offset=L0)
    # ---- surface
    if kind == "tri":
        ax.plot_trisurf(Y, Z, X_of(U), triangles=tri.triangles, cmap=PAST, vmin=0, vmax=Um / Um * 1.0 * Um / Um + 0.0,
                        linewidth=0, antialiased=True, alpha=0.9, shade=False) if False else None
        # facecolours by u
        verts = [np.column_stack([X_of(U)[t], Y[t], Z[t]]) for t in tri.triangles]
        cols = PAST(np.array([U[t].mean() / Um for t in tri.triangles]))
        pc = Poly3DCollection(verts, facecolors=cols, edgecolors="none", alpha=0.92)
        ax.add_collection3d(pc)
        for lev in np.linspace(0.1, 0.9, 9):
            segs = plt.figure().add_subplot().tricontour(Triangulation(Y, Z, tri.triangles), U / Um, levels=[lev]).allsegs[0]
            plt.close("all")
            for sg in segs:
                ax.plot(np.full(len(sg), X_of(lev * Um)), sg[:, 0], sg[:, 1], color="k", lw=0.5)
    else:
        ax.plot_surface(X_of(U), Y, Z, facecolors=PAST(U / Um), rstride=1, cstride=1, linewidth=0,
                        antialiased=True, alpha=0.92, shade=False)
        fig2, ax2 = plt.subplots()
        for lev in np.linspace(0.1, 0.9, 9):
            segs = ax2.contour(Y, Z, U / Um, levels=[lev]).allsegs[0]
            for sg in segs:
                ax.plot(np.full(len(sg), Xw + Us * lev), sg[:, 0], sg[:, 1], color="k", lw=0.5)
        plt.close(fig2)
    # ---- prism edges
    rim = np.array(rim)
    for xe in (L0, Xw, Xe):
        pass
    if kind == "circle":
        for xe in (L0, Xe):
            ax.plot(np.full(len(rim), xe), rim[:, 0], rim[:, 1], **ec)
        for ang in (0, np.pi / 2, np.pi, 3 * np.pi / 2):
            ax.plot([L0, Xe], [0.92 * np.cos(ang)] * 2, [0.92 * np.sin(ang)] * 2, **ec)
    else:
        closed = np.vstack([rim, rim[:1]])
        for xe in (L0, Xe):
            ax.plot(np.full(len(closed), xe), closed[:, 0], closed[:, 1], **ec)
        for p in rim:
            ax.plot([L0, Xe], [p[0]] * 2, [p[1]] * 2, **ec)
    # ---- coordinate triad (on the face)
    s = 0.34 if kind != "tri" else 0.30
    ax.quiver(L0, 0, 0, 0, s, 0, color="#2b2bd9", arrow_length_ratio=0.25, lw=1.4)
    ax.quiver(L0, 0, 0, 0, 0, s * (0.6 if kind == "rect" else 1.0), color="#d11a1a", arrow_length_ratio=0.25, lw=1.4)
    ax.quiver(L0, 0, 0, s * 1.1, 0, 0, color="k", arrow_length_ratio=0.25, lw=1.4)
    ax.text(L0, s + 0.08, 0, r"$y$", fontsize=11)
    ax.text(L0, 0, s * (0.6 if kind == "rect" else 1.0) + 0.1, r"$z$", fontsize=11)
    ax.text(L0 + s * 1.1 + 0.05, 0, -0.08, r"$x$", fontsize=11)
    # ---- flow arrow
    zc = rim[:, 1].min() - 0.12 if kind != "tri" else rim[:, 1].min() - 0.12
    ax.quiver(Xe - 0.55, 0, 0, 0.9, 0, 0, color="k", arrow_length_ratio=0.12, lw=1.2)
    ax.text(Xe + 0.40, 0.0, 0.0, r"$-d\hat{p}/dx$", fontsize=10)
    # ---- labels
    if kind == "rect":
        for (cy, cz, t) in [(-1, 1 / 2.0, r"$(-a,b)$"), (1, 1 / 2.0, r"$(a,b)$"), (-1, -1 / 2.0, r"$(-a,-b)$"), (1, -1 / 2.0, r"$(a,-b)$")]:
            ax.text(L0, cy * 1.12, cz * 1.25, t, fontsize=9, ha="center")
    elif kind == "circle":
        ax.quiver(L0, 0, 0, 0, 0.92 * np.cos(np.pi / 4), 0.92 * np.sin(np.pi / 4), color="k", arrow_length_ratio=0.12, lw=0.8)
        ax.text(L0, 0.6, 0.8, r"$R$", fontsize=10)
    else:
        ax.text(L0, -0.85, -0.55, r"$a$", fontsize=10)
        ax.text(L0, 0.12, 1.12, "apex", fontsize=8)
    ax.text(Xw + 0.35 * Us, 0, rim[:, 1].min() - 0.38, r"$u(y,z)$", fontsize=10)
    ax.text(L0, rim[:, 0].min() - 0.15, rim[:, 1].min() - 0.55, "no-slip walls", fontsize=9)
    ax.set_xlim(L0, Xe + 0.3); ax.set_ylim(-1.2, 1.2); ax.set_zlim(-1.2, 1.2)
    ax.set_box_aspect((1.7, 1.6, 1.0))
    ax.set_axis_off()
    ax.view_init(elev=24, azim=-52)


def schematics():
    from .schematics import schematics as _s
    _s()


def main(what=None):
    """Build the requested figures (default: all)."""
    what = list(what) if what else ["maps", "pipe", "tri", "focus", "3d", "sch"]
    jobs = {"maps": maps_figure, "pipe": lambda: three_panel("pipe"), "tri": lambda: three_panel("tri"),
            "focus": focus_figure, "3d": figure_3d, "sch": schematics}
    for name in what:
        if name not in jobs:
            raise SystemExit("unknown figure '%s'; choose from: %s" % (name, " ".join(jobs)))
        jobs[name]()
        print("done:", name, flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
