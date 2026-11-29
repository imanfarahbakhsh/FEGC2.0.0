# Literature data used for comparison

The figures and tables of the paper compare the computed energy-gradient results with published
results. A small amount of that published information is stored directly in the source code:

| Where | What | Origin |
|---|---|---|
| `fegc/figures.py`, `HANKS_RUO_FOCUS` | loci z/b of the maximum of Hanks' parameter, beta = 1 ... 3 | Hanks and Ruo (1966); digitised to three decimals, **verify against the original** |
| `fegc/hanks_ruo.py`, `HR_TABLE`, `EXP` | theoretical critical Reynolds numbers and experimental points | Hanks and Ruo (1966), Table I and Fig. 2 (read from the figure, about +-30 in Re) |
| `scripts/fig06_wang_comparison.py` | Wang correlation, Tosun et al. values, selected measurement points | Wang et al. (2012) and the original experimental papers cited in the paper |

These numbers are reproduced here only for the purpose of comparison and with reference to their
sources; please cite the original publications when you reuse them. No other third-party data are included.
