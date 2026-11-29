# -*- coding: utf-8 -*-
"""
Comparison of the EGT critical Reynolds number of rectangular ducts with the
theoretical curve and the data compiled by Hanks & Ruo (I&EC Fundamentals 5, 558-561, 1966).

Rectangle |x|<=a, |y|<=b, beta=a/b>=1 (b=1), laminar flow  lap u = -1 (G=mu=rho=1):
  u = sum_{m,n odd} cm cn cos(kx x) cos(ky y)/(kx^2+ky^2),  cm = 4(-1)^((m-1)/2)/(m pi)
  K = |u||grad u| (per Re_p,b), mean velocity Ub from the same series,
  Re_Dh = Ub Dh, Dh = 4 a b/(a+b) = 4 beta/(1+beta)  (standard hydraulic diameter)
  c(beta) = K_max/Re_Dh,  Re_Dh,c = K_c / c(beta).
Maximum is searched on the vertical symmetry axis x=0 (global maximum for beta>1; for beta=1 by symmetry).
"""
import os
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .paths import FIG_DIR

M = np.arange(1, 800, 2)
CM = 4 * (-1.0) ** ((M - 1) // 2) / (M * np.pi)


def c_beta(beta):
    kx = M * np.pi / (2 * beta)
    ky = M * np.pi / 2
    A = CM[:, None] * CM[None, :] / (kx[:, None] ** 2 + ky[None, :] ** 2)   # [m, n]
    Ub = np.sum((CM[:, None] * CM[None, :]) ** 2 / (4 * (kx[:, None] ** 2 + ky[None, :] ** 2)))   # bulk velocity
    # u, ux, uy on the axis x=0 as functions of y
    def K(y):
        cy, sy = np.cos(ky * y), np.sin(ky * y)
        u = np.sum(A * cy[None, :])
        uy = -np.sum(A * (ky * sy)[None, :])
        return abs(u) * abs(uy)           # ux = 0 on x = 0
    ys = np.linspace(0.3, 0.95, 66)
    k0 = ys[np.argmax([K(y) for y in ys])]
    r = minimize_scalar(lambda y: -K(y), bounds=(k0 - 0.02, k0 + 0.02), method="bounded",
                        options=dict(xatol=1e-10))
    Dh = 4 * beta / (1 + beta)
    return -r.fun / (Ub * Dh), r.x


# Hanks & Ruo, Table I (theory, K = 404) and values read from Fig. 2 (+-30 for experiments)
HR_TABLE = [(1.0, 2060), (2.04, 1900), (2.36, 1960), (2.92, 2085), (3.92, 2315)]
HR_PLATES = 2800
EXP = [  # (R, Re_c) re-analysed f.Re data, read from Hanks & Ruo Fig. 2
    (1.0, 2060, "square"), (1.0, 2010, "square"), (2.03, 1945, "Lea-Tadros"), (2.36, 1990, "Lea-Tadros"),
    (2.92, 2085, "Cornish"), (3.50, 1630, "Schiller"), (3.53, 2485, "Nikuradse"), (3.92, 2290, "Allen-Grundberg"),
]


def main():
    print("check against manuscript table (K_max/Re_Dh):")
    for b, ref in ((1, .24137), (1.5, .26692), (2, .26208), (3, .23469), (4, .21252), (5, .19787), (10, .16945)):
        c, y = c_beta(b)
        print(f"  beta={b:4.1f}  c={c:.5f}  (manuscript {ref:.5f})  focus y/b={y:.4f}")
    print("\nHanks-Ruo Table I vs EGT (K_c = 380, 404) and implied K_c = Re_c(HR) * c:")
    for R, Re in HR_TABLE:
        c, _ = c_beta(R)
        print(f"  R={R:5.2f}  c={c:.5f}  EGT380={380 / c:6.0f} EGT404={404 / c:6.0f}  HR={Re}  HR/EGT404={Re / (404 / c):.3f}  K_c,implied={Re * c:.1f}")
    print("\nExperimental points (read from Fig. 2): implied K_c = Re_c,exp * c(beta)")
    ks = []
    for R, Re, who in EXP:
        c, _ = c_beta(R)
        ks.append((R, Re * c, who))
        print(f"  R={R:5.2f} {who:16s} Re_c,exp={Re}  EGT380={380 / c:5.0f} EGT404={404 / c:5.0f}  K_c,impl={Re * c:6.1f}")
    # --- figure
    bb = np.concatenate([np.linspace(1, 2, 11), np.linspace(2.25, 6, 16), [7, 8, 10, 12, 16, 20]])
    cc = np.array([c_beta(b)[0] for b in bb])
    plt.rcParams.update({"font.size": 9})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.7))
    ax.plot(bb, 380 / cc, "C0-", label=r"EGT, $K_c=380$")
    ax.plot(bb, 404 / cc, "C3-", label=r"EGT, $K_c=404$")
    ax.axhline(HR_PLATES, color="0.5", ls=":", lw=1)
    ax.text(10.2, HR_PLATES + 25, "parallel plates, 2800", ha="right", fontsize=8, color="0.35")
    ax.plot(*zip(*HR_TABLE), "ks", mfc="none", label="Hanks and Ruo, theory (Table I)")
    ax.plot([e[0] for e in EXP], [e[1] for e in EXP], "k^", ms=5, label="data re-analysed by Hanks and Ruo")
    ax.set_xlim(0.85, 10.5)
    ax.set_ylim(1300, 3000)
    ax.set_xlabel(r"aspect ratio $R=\beta=a/b$")
    ax.set_ylabel(r"$\mathrm{Re}_{D_h,c}$")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.set_title("(a) Critical Reynolds number", fontsize=9)
    ax2.plot([k[0] for k in ks], [k[1] for k in ks], "k^", ms=5, label="from data")
    ax2.plot([r for r, _ in HR_TABLE], [Re * c_beta(r)[0] for r, Re in HR_TABLE], "ks", mfc="none", label="from Hanks--Ruo theory")
    ax2.axhline(404, color="C3", lw=1)
    ax2.axhline(380, color="C0", lw=1)
    ax2.text(6.4, 408, r"$K_c=404$", color="C3", va="bottom", ha="right", fontsize=8)
    ax2.text(6.4, 376, r"$K_c=380$", color="C0", va="top", ha="right", fontsize=8)
    ax2.set_xlim(0.85, 6.5)
    ax2.set_ylim(300, 600)
    ax2.set_xlabel(r"aspect ratio $R$")
    ax2.set_ylabel(r"$K_c$ implied, $\mathrm{Re}_c\,K_{max}/\mathrm{Re}_{D_h}$")
    ax2.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax2.set_title(r"(b) Critical value implied by each point", fontsize=9)
    fig.tight_layout()
    os.makedirs("figs_rev", exist_ok=True)
    out = os.path.join(FIG_DIR, "hanks_ruo_comparison.png")
    fig.savefig(out, dpi=300)
    print("saved", out)


if __name__ == "__main__":
    main()
