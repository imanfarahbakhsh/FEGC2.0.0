"""Reproduce the numerical tables of the paper (printed to the console; the rectangular-duct
table is also written to output/tables/rectangular_duct_results.csv).

Usage:  python scripts/make_tables.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))

from fegc import circular, hanks_ruo, kmax_rect, rectangular, triangle  # noqa: E402


def banner(text):
    print("\n" + "#" * 96 + "\n# " + text + "\n" + "#" * 96)


def main():
    banner("Rectangular duct: converged primary maximum, truncation study, FD check")
    rectangular.main()
    banner("Rectangular duct: K_max/Re_Dh = c(beta) and comparison with Hanks and Ruo")
    hanks_ruo.main()
    banner("Rectangular duct: closed-form / fitted K_max(beta)")
    kmax_rect.main()
    banner("Circular pipe")
    circular.main()
    banner("Equilateral triangular duct")
    triangle.main()


if __name__ == "__main__":
    main()
