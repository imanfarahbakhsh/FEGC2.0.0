"""Common figure style: Times-type serif (TeX Gyre Termes = Times clone, same metrics as newtx text) for all text,
STIX (Times-like) for mathematics, so that the figures match the manuscript text."""
import matplotlib
from matplotlib import font_manager as fm

def set_style(base=9):
    names = {f.name for f in fm.fontManager.ttflist}
    for cand in ("Times New Roman", "TeX Gyre Termes", "Liberation Serif", "STIXGeneral"):
        if cand in names:
            fam = cand
            break
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": [fam, "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": base, "axes.labelsize": base,
        "axes.titlesize": base, "xtick.labelsize": base - 1, "ytick.labelsize": base - 1,
        "legend.fontsize": base - 1, "savefig.dpi": 400, "savefig.bbox": "tight",
        "axes.unicode_minus": True,
    })
    return fam


def autocrop(path, pad=18):
    """trim the white margin of a saved PNG"""
    from PIL import Image, ImageChops
    im = Image.open(path).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    box = ImageChops.difference(im, bg).getbbox()
    if box:
        l, t, r, b = box
        im = im.crop((max(l - pad, 0), max(t - pad, 0), min(r + pad, im.width), min(b + pad, im.height)))
    im.save(path)
