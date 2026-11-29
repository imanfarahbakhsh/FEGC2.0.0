#!/usr/bin/env python3
"""
Convergence and verification study for the energy-gradient function K(y,z)
in fully developed laminar flow through a rectangular duct
(POF manuscript: projection-based 3D EGT, Eq. (39)).

Geometry (as in the manuscript): -a <= y <= a, -b <= z <= b, beta = a/b.
Nondimensionalisation: a = 1, b = 1/beta.  K is reported as
    K / Re_p,a  with Re_p,a = rho a^3 (-dp/dx) / mu^2   (manuscript, Eq. (40))
    K / Re_p,b  with Re_p,b = rho b^3 (-dp/dx) / mu^2   (= K/Re_p,a * beta^3)
    K / Re_Dh   with Re_Dh  = rho U_bulk D_h / mu, D_h = 4ab/(a+b)

From Eq. (39):  K / Re_p,a = (128/pi^5) |S1| sqrt(Sy^2 + Sz^2), with
    S1 = sum s_n/n^3 [1 - cosh(k z)/cosh(k b)] cos(k y)
    Sy = sum s_n/n^2 [1 - cosh(k z)/cosh(k b)] sin(k y)
    Sz = sum s_n/n^2 [sinh(k z)/cosh(k b)]     cos(k y)
    s_n = (-1)^((n-1)/2), k = n pi / (2a), n = 1,3,5,...
(Note: Sz contains cos(k y); it is missing in the manuscript's Eq. (38).)

Parts:
  1. Converged location of the primary maximum on the vertical symmetry
     axis (y = 0), where the series converge rapidly -> Table I values.
  2. Truncation study of the *global* maximum (2D search) vs N, showing that
     the off-axis maxima at beta = 5, 10 are a truncation artefact.
  3. Plateau flatness: K(y, z*)/K_max along the span.
  4. Secondary (lateral) maxima on z = 0 for beta near 1, evaluated with
     the series expanded in the other direction (accurate on that axis).
  5. Independent check: second-order finite-difference Poisson solve.
  6. Analytic limits (plane Poiseuille) and predicted Re_Dh,c for K_c = 385.

Usage:  python -m fegc.rectangular   (writes output/tables/rectangular_duct_results.csv)
Requires numpy, scipy.
"""
import csv
import os
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import diags, kron, identity
from scipy.sparse.linalg import spsolve

PI = np.pi


# ---------------------------------------------------------------------------
# Series evaluation (overflow-safe cosh/sinh ratios)
# ---------------------------------------------------------------------------
def _ratios(k, d, W):
    """cosh(k d)/cosh(k W) and sinh(k d)/cosh(k W) for |d| <= W, overflow-safe."""
    ad = np.abs(d)
    e = np.exp(k * (ad - W)) / (1.0 + np.exp(-2.0 * k * W))
    rc = e * (1.0 + np.exp(-2.0 * k * ad))
    rs = np.sign(d) * e * (1.0 - np.exp(-2.0 * k * ad))
    return rc, rs


def series_fields(c, d, L, W, N):
    """u, du/dc, du/dd for a duct |c| <= L (cos direction), |d| <= W (cosh
    direction); velocity in units of (-dp/dx)/mu with lengths as given.
    c, d may be arrays of equal shape."""
    c = np.atleast_1d(np.asarray(c, float))
    d = np.atleast_1d(np.asarray(d, float))
    n = np.arange(1, 2 * N, 2, dtype=float)[:, None]
    s = (-1.0) ** ((n - 1) // 2)
    k = n * PI / (2.0 * L)
    rc, rs = _ratios(k, d[None, :], W)
    pre = 16.0 * L**2 / PI**3
    cos_, sin_ = np.cos(k * c[None, :]), np.sin(k * c[None, :])
    u = pre * (s / n**3 * (1 - rc) * cos_).sum(0)
    uc = -pre * (s / n**3 * k * (1 - rc) * sin_).sum(0)
    ud = -pre * (s / n**3 * k * rs * cos_).sum(0)
    return u, uc, ud


def K_over_Rep_a(y, z, beta, N):
    """K / Re_p,a with the manuscript's orientation (a = 1, b = 1/beta).
    With velocity in units a^2(-dp/dx)/mu and a = 1, K/Re_p,a = |u||grad u|."""
    u, uy, uz = series_fields(y, z, 1.0, 1.0 / beta, N)
    return np.abs(u) * np.hypot(uy, uz)


def bulk_over_Up(beta, N=2000):
    """U_bulk / U_p with U_p = a^2(-dp/dx)/mu (term-wise exact integration)."""
    b = 1.0 / beta
    n = np.arange(1, 2 * N, 2, dtype=float)
    s = (-1.0) ** ((n - 1) // 2)
    k = n * PI / 2.0
    return (16 / PI**3 * (s / n**3) * (s / k) * (1 - np.tanh(k * b) / (k * b))).sum()


# ---------------------------------------------------------------------------
# Part 1: converged primary maximum on y = 0
# ---------------------------------------------------------------------------
def primary_max(beta, N=2000):
    b = 1.0 / beta
    f = lambda z: -K_over_Rep_a(0.0, z, beta, N)[0]
    r = minimize_scalar(f, bounds=(0.2 * b, 0.95 * b), method="bounded",
                        options={"xatol": 1e-13})
    return r.x / b, -r.fun          # z*/b, K_max/Re_p,a


# ---------------------------------------------------------------------------
# Part 2: global maximum vs truncation order (2D search)
# ---------------------------------------------------------------------------
def global_max(beta, N, ng=161):
    b = 1.0 / beta
    Y, Z = np.meshgrid(np.linspace(0, 1, ng), np.linspace(0, b, ng))
    K = K_over_Rep_a(Y.ravel(), Z.ravel(), beta, N)
    i = K.argmax()
    r = minimize(lambda p: -K_over_Rep_a(p[0], p[1], beta, N)[0],
                 [Y.ravel()[i], Z.ravel()[i]], method="Nelder-Mead",
                 options={"xatol": 1e-10, "fatol": 1e-15, "maxiter": 4000})
    return abs(r.x[0]), abs(r.x[1]) * beta, -r.fun   # y/a, z/b, K/Re_p,a


# ---------------------------------------------------------------------------
# Part 4: lateral (secondary) maxima on z = 0, series in the other direction
# ---------------------------------------------------------------------------
def lateral_max(beta, N=2000):
    """Units of b: |y| <= beta (cosh direction), |z| <= 1 (cos direction).
    Returns y/a of the lateral maximum, K_lat/K_primary and d2K/dz2 there."""
    K = lambda z, y: (lambda u, uc, ud: np.abs(u) * np.hypot(uc, ud))(
        *series_fields(z, y, 1.0, beta, N))
    r = minimize_scalar(lambda y: -K(0.0, y)[0], bounds=(0.3 * beta, 0.98 * beta),
                        method="bounded", options={"xatol": 1e-12})
    yl = r.x
    h = 1e-3
    curv = (K(h, yl)[0] - 2 * K(0.0, yl)[0] + K(-h, yl)[0]) / h**2
    zs, Kp = primary_max(beta)
    return yl / beta, (-r.fun) / (Kp * beta**3), curv   # K in units Re_p,b


# ---------------------------------------------------------------------------
# Part 5: independent finite-difference check
# ---------------------------------------------------------------------------
def fd_check(beta, ny=None, nz=161):
    """Solve u_yy + u_zz = -1 on the full cross-section (2nd-order FD),
    a = 1, b = 1/beta; return z*/b of max K on y = 0 and K_max/Re_p,a."""
    b = 1.0 / beta
    ny = ny or int(round((nz - 1) * beta)) + 1
    y = np.linspace(-1, 1, ny); z = np.linspace(-b, b, nz)
    hy, hz = y[1] - y[0], z[1] - z[0]
    my, mz = ny - 2, nz - 2
    Dy = diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(my, my)) / hy**2
    Dz = diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(mz, mz)) / hz**2
    A = kron(identity(mz), Dy) + kron(Dz, identity(my))
    u = np.zeros((nz, ny))
    u[1:-1, 1:-1] = spsolve(A.tocsc(), -np.ones(my * mz)).reshape(mz, my)
    uz, uy = np.gradient(u, hz, hy, edge_order=2)
    K = np.abs(u) * np.hypot(uy, uz)
    j0 = ny // 2
    col = K[:, j0]
    i = np.argmax(col[nz // 2:]) + nz // 2
    # parabolic refinement
    c0, c1, c2 = col[i - 1], col[i], col[i + 1]
    dz = 0.5 * (c0 - c2) / (c0 - 2 * c1 + c2)
    return (z[i] + dz * hz) / b, c1 - 0.25 * (c0 - c2) * dz


# ---------------------------------------------------------------------------
def main():
    betas = [1, 1.5, 2, 3, 4, 5, 10]
    rows = []
    Kc = 385.0
    print("=" * 96)
    print("Part 1/6 - converged primary maximum (y = 0), with Re_Dh,c predicted for K_c = 385")
    print(f"{'beta':>5} {'z*/b':>10} {'Kmax/Re_pa':>12} {'Kmax/Re_pb':>11} {'Kmax/Re_Dh':>11} {'Re_Dh,c':>8}")
    for beta in betas:
        zb, Ka = primary_max(beta)
        b = 1.0 / beta
        ReDh_over_Rep = bulk_over_Up(beta) * 4 * b / (1 + b)
        KDh = Ka / ReDh_over_Rep
        rows.append(dict(beta=beta, z_over_b=zb, K_Rep_a=Ka, K_Rep_b=Ka * beta**3,
                         K_ReDh=KDh, ReDh_c_Kc385=Kc / KDh))
        print(f"{beta:5g} {zb:10.6f} {Ka:12.6e} {Ka*beta**3:11.6f} {KDh:11.5f} {Kc/KDh:8.0f}")
    print(f"plane Poiseuille: z*/b = 1/sqrt3 = {1/np.sqrt(3):.6f}, "
          f"K/Re_pb = 1/(3 sqrt3) = {1/(3*np.sqrt(3)):.6f}, K/Re_Dh = {1/(4*np.sqrt(3)):.5f}, "
          f"Re_Dh,c = {Kc*4*np.sqrt(3):.0f}")

    print("=" * 96)
    print("Part 2/6 - global maximum vs truncation order N (manuscript's series)")
    for beta in [5, 10]:
        for N in [25, 50, 100, 200, 400]:
            ya, zb, K = global_max(beta, N)
            print(f"  beta={beta:3g}  N={N:4d}  y/a={ya:.6f}  z/b={zb:.6f}  K/Re_pa={K:.6e}")

    print("=" * 96)
    print("Part 3/6 - plateau flatness K(y, z*)/K_max")
    for beta in [2, 3, 4, 5, 10]:
        zb, Ka = primary_max(beta)
        ys = np.array([0.25, 0.5, 0.75])
        Ky = K_over_Rep_a(ys, np.full(3, zb / beta), beta, 2000) / Ka
        print(f"  beta={beta:3g}  y/a=0.25,0.50,0.75 ->  " + "  ".join(f"{v:.5f}" for v in Ky))

    print("=" * 96)
    print("Part 4/6 - secondary (lateral) maxima on z = 0")
    for beta in [1.0, 1.05, 1.2, 1.5, 2.0, 3.0, 4.0, 5.0, 10.0]:
        ya, ratio, curv = lateral_max(beta)
        kind = "local max" if curv < 0 else "saddle"
        print(f"  beta={beta:4.2f}  y/a={ya:.5f}  K_lat/K_max={ratio:.4f}  d2K/dz2={curv:+.3f} ({kind})")
    print("  -> secondary maxima persist for all beta, tending to ~0.50 K_max next to the side walls.")

    print("=" * 96)
    print("Part 5/6 - independent finite-difference check (2nd order, uniform grid)")
    for beta in [1, 2, 4]:
        for nz in [41, 81, 161]:
            zb, K = fd_check(beta, nz=nz)
            print(f"  beta={beta}  nz={nz:4d}  z*/b={zb:.5f}  K/Re_pa={K:.6e}")

    print("=" * 96)
    from .paths import TABLE_DIR
    out = os.path.join(TABLE_DIR, "rectangular_duct_results.csv")
    print("Part 6/6 - writing", out)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
