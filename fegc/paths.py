"""Output locations used by all scripts (created on first import).

Everything the package writes goes below ``<repository>/output`` so that the
source tree stays clean. The paths are built with ``os.path`` and therefore work
on Windows, Linux and macOS.
"""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
OUTPUT_DIR = os.path.join(ROOT, "output")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")

for _d in (FIG_DIR, TABLE_DIR):
    os.makedirs(_d, exist_ok=True)
