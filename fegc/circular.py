"""Circular pipe (Hagen-Poiseuille flow): closed-form energy-gradient function.

With u = U_c (1 - xi^2), xi = r/R, -dp/dx = 4 mu U_c / R^2, Re_D = rho U_b D / mu,
U_b = U_c / 2 and D = 2 R:

    K = rho u |du/dr| / |dp/dx| = Re_D xi (1 - xi^2) / 2,
    K_max = Re_D / (3 sqrt(3))  at  xi = 1/sqrt(3)   (a ring, not a point).
"""
import numpy as np

K_OVER_RE_MAX = 1.0 / (3.0 * np.sqrt(3.0))     # K_max / Re_D
XI_MAX = 1.0 / np.sqrt(3.0)                    # radial position of the maximum, r/R


def k_over_re(xi):
    """K / Re_D as a function of the normalised radius xi = r/R."""
    xi = np.asarray(xi, float)
    return xi * (1.0 - xi**2) / 2.0


def critical_reynolds(kc):
    """Critical Reynolds number Re_D,c = 3 sqrt(3) K_c for a given critical value K_c."""
    return kc / K_OVER_RE_MAX


def main():
    print("K_max/Re_D = %.6f at r/R = %.6f" % (K_OVER_RE_MAX, XI_MAX))
    for kc in (380, 385, 389, 404):
        print("K_c = %d -> Re_D,c = %.0f" % (kc, critical_reynolds(kc)))


if __name__ == "__main__":
    main()
