#!/usr/bin/env python3
"""K_max(beta) for the rectangular duct 2a x 2b, beta=a/b>=1, K = rho u|grad u|/G, Re_p = rho G b^3/mu^2.
Exact: K_max/Re_p = max_z F(z;beta) on the mid-plane y=0 (series below).
Asymptotic (beta >~ 2.5): (1/(3 sqrt3)) [1 - 2.060 sech(pi beta/2)]
Fit (beta>=1, error <0.2%):  (1/(3 sqrt3)) [1 - 2.112 s/(1+0.747 s)],  s = sech(pi beta/2)
K_max = c(beta) Re_Dh,  c = (K_max/Re_p)/(Ub* Dh*), Dh* = 4 beta/(1+beta), Ub* = bulk velocity in G b^2/mu.
Writes Kmax_vs_Re_beta.png (K_max vs Re_Dh for several beta; K_max vs beta for several Re_Dh)."""
import os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
Kinf = 1/(3*np.sqrt(3)); k = np.arange(40); lam = (2*k+1)*np.pi/2; sg = (-1.0)**k
def F(z, beta):
    s = np.exp(-lam*beta)*2/(1+np.exp(-2*lam*beta))          # sech(lam beta), overflow-safe
    u = (1-z**2)/2 - 2*np.sum(sg*s*np.cos(lam*z)/lam**3)
    uz = -z + 2*np.sum(sg*s*np.sin(lam*z)/lam**2)
    return u*abs(uz)
def Kmax_exact(beta):
    r = minimize_scalar(lambda z: -F(z, beta), bounds=(0.4, 0.9), method="bounded", options={"xatol": 1e-12})
    return -r.fun, r.x
def Kmax_asym(beta): return Kinf*(1-2.0597*np.exp(-np.pi*beta/2)*2/(1+np.exp(-np.pi*beta)))
def Kmax_fit(beta):
    s = 2*np.exp(-np.pi*beta/2)/(1+np.exp(-np.pi*beta)); return Kinf*(1-2.112*s/(1+0.747*s))
def Ub(beta):
    n = np.arange(1, 400, 2); return (1/3)*(1-192/(np.pi**5*beta)*np.sum(np.tanh(n*np.pi*beta/2)/n**5))
def c_of_beta(beta, K=None):
    K = Kmax_exact(beta)[0] if K is None else K
    return K/(Ub(beta)*4*beta/(1+beta))
def main():
    from .paths import FIG_DIR as d
    for b in (1, 1.5, 2, 3, 4, 5, 10):
        print("beta=%4.1f Kmax/Re_p=%.6f zf=%.5f fit=%.6f asym=%.6f c=%.5f" % (b, *Kmax_exact(b), Kmax_fit(b), Kmax_asym(b), c_of_beta(b)))
    betas = [1, 1.5, 2, 3, 5, 10]; Re = np.linspace(0, 3200, 100)
    cinf = 1/(4*np.sqrt(3))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    cols = ["#000000", "#D55E00", "#E69F00", "#009E73", "#0072B2", "#56B4E9", "#CC79A7"]
    sty = ["-", "-", "--", "-", "-", "-", "--"]
    for b, col, ls in zip(betas+[np.inf], cols, sty):
        c = cinf if b == np.inf else c_of_beta(b); lab = r"$\infty$" if b == np.inf else "%g" % b
        ax[0].plot(Re, c*Re, color=col, ls=ls, label=r"$\beta=$" + lab)
        ax[0].plot(380/c, 380, "o", color=col, ms=4)               # critical Re for K_c=380
    ax[0].axhspan(380, 404, color="0.8", alpha=.8, label=r"$K_c=380$--$404$")
    ax[0].set_xlim(0, 3000); ax[0].set_ylim(0, 600)
    ax[0].set_xlabel(r"$\mathrm{Re}_{D_h}$"); ax[0].set_ylabel(r"$K_{max}$"); ax[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper left"); ax[0].set_title("(a)")
    bb = np.linspace(1, 10, 181); cb = np.array([c_of_beta(b) for b in bb])
    for R, col in zip((1000, 1500, 2000, 2500, 3000), plt.cm.plasma(np.linspace(0, .8, 5))):
        ax[1].plot(bb, cb*R, color=col, label=r"$\mathrm{Re}_{D_h}=%d$" % R)
    ax[1].axhspan(380, 404, color="0.8", alpha=.8, label=r"$K_c=380$--$404$")
    ax[1].set_xlabel(r"aspect ratio $\beta$"); ax[1].set_ylabel(r"$K_{max}$"); ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("(b)")
    fig.tight_layout(); fig.savefig(os.path.join(d, "Kmax_vs_Re_beta.png"), dpi=200)


if __name__ == "__main__":
    main()
