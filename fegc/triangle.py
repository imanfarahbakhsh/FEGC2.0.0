# -*- coding: utf-8 -*-
"""
Energy-gradient function K for fully developed laminar flow in an
equilateral triangular duct (side a, apex at the top of the plots).

Exact base flow:   u = G/(4 h mu) * (h - z)(z^2 - 3 y^2),  h = sqrt(3) a/2,
with z measured from the apex and G = -dp/dx.  Then  nabla^2 u = -G/mu.
For unidirectional flow K = rho |u| |grad u| / G   (Eq. K_pressure_grad).

Non-dimensionalisation (a = 1):
    K / Re_p = f |grad f| / 12,   f = (h - z)(z^2 - 3 y^2),
    Re_p     = rho G a^3 / mu^2
    Re_Dh    = rho U_b D_h / mu = Re_p / (80 sqrt 3)       (U_b = G a^2/(80 mu),
                                                            D_h = a/sqrt 3,  f.Re = 40/3)
Hence  K_max / Re_Dh = 80 sqrt(3) * (K_max/Re_p),  Re_Dh,c = K_c / (K_max/Re_Dh).

Outputs: console table, output/figures/K_triangle.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from .paths import FIG_DIR

H = np.sqrt(3.0) / 2.0          # altitude for a = 1
KC_LIST = (385.0, 389.0, 404.0)  # EGT (Dou) and Hanks critical values


def f_and_grad(y, z):
    f = (H - z) * (z**2 - 3.0 * y**2)
    fy = -6.0 * y * (H - z)
    fz = -(z**2 - 3.0 * y**2) + 2.0 * z * (H - z)
    return f, fy, fz


def K_over_Rep(y, z):
    f, fy, fz = f_and_grad(y, z)
    return np.abs(f) * np.hypot(fy, fz) / 12.0


def inside(y, z, tol=1e-12):
    return (z <= H + tol) & (z >= -tol) & (np.abs(y) <= z / np.sqrt(3.0) + tol)


def find_foci():
    """All distinct local maxima of K from a multi-start polish, sorted by K."""
    found = []
    for y0 in np.linspace(-0.4, 0.4, 25):
        for z0 in np.linspace(0.05, 0.84, 25):
            if not inside(y0, z0, -1e-3):
                continue
            r = minimize(lambda p: -K_over_Rep(p[0], p[1]), [y0, z0],
                         method="Nelder-Mead",
                         options=dict(xatol=1e-13, fatol=1e-18, maxiter=5000))
            y, z = r.x
            if not inside(y, z, 1e-9):
                continue
            k = -r.fun
            if not any(abs(y - s[0]) < 1e-5 and abs(z - s[1]) < 1e-5 for s in found):
                found.append((y, z, k))
    return sorted(found, key=lambda t: -t[2])


def main():
    with np.errstate(all="ignore"):      # the optimiser may probe far outside the triangle
        foci = find_foci()
    kmax = foci[0][2]
    prim = [t for t in foci if abs(t[2] - kmax) < 1e-9 * kmax]
    sec = [t for t in foci if abs(t[2] - kmax) >= 1e-9 * kmax]

    c_Dh = 80.0 * np.sqrt(3.0) * kmax
    print("=" * 66)
    print("Equilateral triangular duct (a = 1)")
    print(f"  K_max / Re_p   = {kmax:.8f}")
    print(f"  K_max / Re_Dh  = {c_Dh:.6f}")
    for kc in KC_LIST:
        print(f"  Re_Dh,c (K_c = {kc:.0f}) = {kc / c_Dh:.1f}")
    print(f"  primary foci: {len(prim)}")
    for y, z, k in prim:
        # distance to nearest wall in units of the inradius h/3
        d_base = H - z
        d_l = abs(np.sqrt(3.0) * y - z) / 2.0
        d_r = abs(np.sqrt(3.0) * y + z) / 2.0
        d = min(d_base, d_l, d_r)
        print(f"    (y/a, z/a) = ({y:+.6f}, {z:.6f})   z/h = {z / H:.6f}"
              f"   wall distance / inradius = {d / (H / 3.0):.4f}")
    zeta = (10.0 + np.sqrt(10.0)) / 15.0
    print(f"  closed form on the altitude: z/h = (10+sqrt10)/15 = {zeta:.6f}")
    for y, z, k in sec:
        print(f"  secondary local max: (y,z)=({y:+.5f},{z:.5f})  K/Kmax={k / kmax:.4f}")
    # value of K at the centroid-adjacent apex-side local maximum on the altitude
    zeta2 = (10.0 - np.sqrt(10.0)) / 15.0
    kk = K_over_Rep(0.0, zeta2 * H)
    print(f"  altitude local max toward apex: z/h = {zeta2:.4f}, K/Kmax = {kk / kmax:.4f}")

    # ---- figure ------------------------------------------------------
    N = 801
    ys = np.linspace(-0.5, 0.5, N)
    zs = np.linspace(0.0, H, N)
    Y, Z = np.meshgrid(ys, zs)
    K = np.where(inside(Y, Z), K_over_Rep(Y, Z) / kmax, np.nan)

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.9),
                                  gridspec_kw=dict(width_ratios=[1.15, 1]))
    cf = ax.contourf(Y, Z, K, levels=np.linspace(0, 1, 41), cmap="plasma", vmin=0, vmax=1)
    ax.contour(Y, Z, K, levels=[0.9], colors="w", linewidths=0.9, linestyles="--")
    ax.contour(Y, Z, K, levels=[0.99], colors="w", linewidths=1.2)
    ax.plot([0, 0.5, -0.5, 0], [0, H, H, 0], "k", lw=1.6)
    ax.scatter([t[0] for t in prim], [t[1] for t in prim], marker="+", s=90,
               color="w", linewidths=1.8)
    ax.set_xlabel(r"$y/a$")
    ax.set_ylabel(r"$z/a$")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"$K/K_{max}$")
    ax.set_title("(a) Normalised energy-gradient function", fontsize=9)

    zz = np.linspace(0, H, 4001)
    ax2.plot(zz / H, K_over_Rep(0 * zz, zz) / kmax, "k")
    ax2.axvline(zeta, color="C3", ls="--", lw=0.9)
    ax2.set_xlabel(r"$z/h$ along the altitude (apex $\to$ base)")
    ax2.set_ylabel(r"$K/K_{max}$")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1.05)
    ax2.text(zeta - 0.02, 0.35, r"$z/h=\frac{10+\sqrt{10}}{15}$", rotation=90,
             ha="right", va="center", color="C3", fontsize=8)
    ax2.set_title("(b) Profile on a symmetry axis ($y=0$)", fontsize=9)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "K_triangle.png")
    fig.savefig(out, dpi=300)
    print("saved", out)


if __name__ == "__main__":
    main()
