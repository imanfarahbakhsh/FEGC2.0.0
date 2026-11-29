"""Run everything: numerical tables, then all figures.

    python run_all.py              # tables + figures
    python run_all.py --tables     # tables only
    python run_all.py --figures    # figures only

Results are written to the folder  output/  (figures/ and tables/).
"""
import argparse
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", action="store_true", help="only the numerical tables")
    ap.add_argument("--figures", action="store_true", help="only the figures")
    args = ap.parse_args()
    both = not (args.tables or args.figures)

    if both or args.tables:
        from scripts import make_tables
        make_tables.main()
    if both or args.figures:
        from fegc import figures
        figures.main()
        runpy.run_path(os.path.join(HERE, "scripts", "fig06_wang_comparison.py"), run_name="__main__")
    print("\nFinished. Results are in:", os.path.join(HERE, "output"))


if __name__ == "__main__":
    main()
