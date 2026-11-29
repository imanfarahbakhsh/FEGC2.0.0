"""Fig. 6 (single panel): Re_Dh,c(beta) for rectangular ducts; grey band K_c=380-404, Tosun et al., Hanks-Ruo calc., Wang correlation,
and the measurement points of the database of Wang et al. closest to the band (checked against the source papers) and Li and Olsen."""
import os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from fegc.kmax_rect import c_of_beta
from fegc.plotstyle import set_style
from fegc.paths import FIG_DIR
set_style(9)
W = lambda a: 2689*(1-1.515*a+0.237*a**2+4.336*a**3-7.563*a**4+5.332*a**5-1.409*a**6)
R = [1, 2.04, 2.36, 2.92, 3.92]
TOSUN = [1673, 1547, 1600, 1706, 1888]; HRC = [2060, 1900, 1960, 2085, 2315]
HRD = [(1,2060),(1,2010),(2.03,1945),(2.36,1990),(2.92,2085),(3.50,1630),(3.53,2485),(3.92,2290)]
# Validated / selected measurement points (Re_Dh,c as read by Wang et al. 2012 from the original papers; see Table "tab:valid")
# (label, beta=long/short side, Re, verifiable_in_source)
SEL = [("Agostini", 2.23, 1493, True), ("Chen 3x6", 2.0, 1547, True), ("Ma", 20.0, 2500, True), ("Lee&Lee 1x20", 20.0, 2618, True), ("Mishima 2.45", 16.33, 2317, True), ("Mishima 1.07", 37.38, 2767, True)]
ALL = SEL + [("Lee&Lee 0.4x20", 50.0, 2251, True), ("Chen 3x3", 1.0, 1152, True), ("Chen 3x9", 3.0, 2528, False)]
LI = [(1.03,1535),(3.05,1765),(4.0,1867),(5.69,1837)]; LI_EXCL = [(1.03,1885),(2.09,2315)]
bb = np.logspace(0, np.log10(40), 200); cb = np.array([c_of_beta(b) for b in bb])
print("point  beta  Re  K_implied=Re*c  Re_c(380) Re_c(404)")
for n, be, Re, v in ALL + [("Li", b, r, True) for b, r in LI + LI_EXCL]:
    c = c_of_beta(be); print(n, be, Re, round(Re*c), round(380/c), round(404/c))
print("beta   Tosun  ours404  HR_calc  ours389  Wang   ratio HR/Tosun")
for r, t, h in zip(R, TOSUN, HRC):
    print(r, t, round(404/c_of_beta(r)), h, round(389/c_of_beta(r)), round(W(1/r)), "%.3f" % (h/t))
from matplotlib import cm
C = [cm.plasma(v) for v in np.linspace(0.02, 0.80, 9)]
fig, a = plt.subplots(figsize=(7.4, 5.0))
h = {}
h["band"] = a.fill_between(bb, 380/cb, 404/cb, color="0.85", label=r"present: $K_c=380$ (lower) to $404$ (upper)")
a.plot(bb, 380/cb, color="0.5", lw=0.8); a.plot(bb, 404/cb, color="0.5", lw=0.8)
bw = np.logspace(0, np.log10(40), 300)
h["wang"], = a.plot(bw, W(1/bw), color=C[1], lw=1.8, label="Wang et al. correlation")
def pt(key, x, y, m, c, fill, label, ms=7):
    h[key], = a.plot(x, y, m, color=c, mfc=(c if fill else "white"), ms=ms, mew=1.5, ls="none", label=label)
pt("tosun", R, TOSUN, "D", C[0], False, "Tosun et al. (corrected Hanks--Ruo)")
pt("hr", R, HRC, "s", C[0], True, r"Hanks--Ruo calc., $\times\sqrt{3/2}$ too high")
pt("sch", [3.52], [1630], "o", C[2], True, "Schiller 1923 (7.9x27.8 mm; first departure, Fig. 7)")
pt("ago", [2.23], [1493], "^", C[3], False, "Agostini et al. 2002", 8)
pt("chen", [2.0], [1547], "v", C[4], False, "Chen et al. 2007 (3x6 mm)", 8)
pt("ma", [20.0], [2500], "^", C[5], True, "Ma et al. 2011", 8)
pt("lee", [20.0], [2618], "D", C[6], True, "Lee & Lee 2001 (1x20 mm)")
pt("mis", [16.33, 37.38], [2317, 2767], "v", C[7], True, "Mishima et al. 1993 (2.45 and 1.07x40 mm; min. of $\\lambda$)", 8)
pt("li05", [1.03], [1535], "o", cm.plasma(0.92), False, "Li et al. 2005")
pt("li06", [3.05, 4.0, 5.69], [1765, 1867, 1837], "p", C[8], False, "Li & Olsen 2006", 8)
a.set_xscale("log"); a.set_xlim(0.9, 45); a.set_ylim(1000, 3050)
a.set_xlabel(r"aspect ratio $\beta$"); a.set_ylabel(r"$\mathrm{Re}_{D_h,c}$")
top = [h[k] for k in ("band", "wang", "tosun", "hr", "sch")]
bot = [h[k] for k in ("ago", "chen", "ma", "lee", "mis", "li05", "li06")]
kw = dict(fontsize=7.5, frameon=False, borderpad=0.5, labelspacing=0.3, handletextpad=0.5)
l1 = a.legend(handles=top, loc="upper left", **kw); a.add_artist(l1)
a.legend(handles=bot, loc="lower right", **kw)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "Wang_comparison.png"), dpi=200, bbox_inches="tight", pad_inches=0.05)
