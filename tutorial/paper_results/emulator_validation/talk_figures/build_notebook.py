"""Builds emulator_talk_figures.ipynb (run once; edit the notebook afterwards, not this file)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# TPayne-spice-harps: talk figures

Figures for the emulator talk, in three parts:

1. **Final product**: the released `mjablonska/TPayne-spice-harps-interp` v1.2.0.
2. **My fixes and attributions**: what changed on top of Tomasz's original `RozanskiT/TPayne-spice-harps`.
3. **Student networks**: distillation attempts.

**Edit the style cell below** to restyle every figure at once. `STYLE = "slides"` matches the talk deck
(`~/code/website/spice-slides`); `STYLE = "latex"` is the Computer Modern version. Output goes to `figures_<STYLE>/`.
Figure cells read only from the style cell.

All inputs are in `data/` (copied from Gadi `/scratch/y89/mj8805/emu_check` and
`/scratch/mk27/mj8805/aet-distill/runs` on 2026-11-29). Figures are written as PNG and PDF to `OUT_DIR`.
""")

code(r'''
# ================================================================ STYLE: edit here, applies to every figure
import os
from pathlib import Path

# Two presets. "slides": matches the UniMelb SPICE deck (~/code/website/spice-slides/deck.js): off-white
# background, Gelasio, outward ticks, black data, magenta model, orange/blue comparisons, italic grey captions.
# "latex": Computer Modern, inward mirrored ticks with minor ticks, bubblegum + validated colourblind-safe set.
# Everything below the preset choice can still be edited by hand.
STYLE = os.environ.get("TALK_STYLE", "slides")      # "slides" or "latex"

DATA = Path("data")
OUT_DIR = Path(f"figures_{STYLE}")  # where PNG + PDF go
SAVE = True
DPI_PNG = 200

# --- sizes (shared by both presets)
FONT_SIZE = 14                    # base size; titles, labels and ticks scale from it
TITLE_SIZE = FONT_SIZE + 1
SMALL = FONT_SIZE - 2             # annotations and legends
FIG_W = 13.0                      # inches, full-slide width; heights are set per figure as FIG_W * ratio
LINE_W = 1.8
THIN_W = 0.8                      # residual spectra
MARKER = 8
TITLE_LOC = "left"                # "left" or "center"
SHOW_TITLES = True                # turn off to put titles on the slide instead
GRID = False
LEGEND_FONT = SMALL               # legends: one borderless legend above each figure
LEGEND_GAP = 0.01                 # space between the top of the plot (titles) and the legend, figure fraction
LEGEND_HANDLE_W = 4.0             # line width of the legend handles (thicker than the plotted lines, for talks)
BAND_ALPHA = 0.18

if STYLE == "slides":
    FONT_FILES = sorted((DATA / "fonts").glob("gelasio-*.ttf"))
    FONT_SERIF = "Gelasio"
    MATH = dict(fontset="custom", rm="Gelasio", it="Gelasio:italic", bf="Gelasio:bold")
    BG = "#fdfdfd"                 # deck background
    TITLE_STYLE, TITLE_COLOR = "italic", "#6d6670"
    TICK_DIR, MIRROR_TICKS, MINOR_TICKS = "out", False, False
    MAJOR_LEN, MINOR_LEN, MAJOR_W, MINOR_W = 5.0, 2.5, 1.0, 0.8
    CMAP = "deck.heat"             # the deck's temperature map: navy -> purple -> pink -> peach
    INK, GREY, MAG, ORANGE, BLUE, RED, PINK = "#111111", "#6d6670", "#b0179a", "#f2733a", "#3b6fd8", "#e8141c", "#e45cae"
    CAT = [MAG, ORANGE, BLUE, PINK]
    C = dict(
        ink=INK, ink2=GREY, shade="#efedf0", shade_dark="#d9d4dc", turbospectrum=INK,
        v120=MAG, first_release=ORANGE, v2=ORANGE, v100=ORANGE, v2b=BLUE,
        interpolated=MAG, snapped=ORANGE,
        tpayne=MAG, payne=ORANGE, payne_big=BLUE,
        star_a=ORANGE, star_b=BLUE,              # K giant orange, F star blue, as on the TZ For slide
        student_tf=ORANGE, student_split=BLUE,
        target=RED,
    )
else:  # "latex"
    FONT_FILES = sorted((DATA / "fonts").glob("cmun*.otf"))
    FONT_SERIF = "CMU Serif"
    MATH = dict(fontset="cm")
    BG = "#ffffff"
    TITLE_STYLE, TITLE_COLOR = "normal", "#191919"
    TICK_DIR, MIRROR_TICKS, MINOR_TICKS = "in", True, True
    MAJOR_LEN, MINOR_LEN, MAJOR_W, MINOR_W = 7.0, 3.5, 1.0, 0.8   # major ticks longer than minor ones
    CMAP = "cmr.bubblegum"
    # colourblind-safe for any pair (CVD dE >= 11.5, normal vision dE >= 24), in bubblegum's indigo-raspberry-peach range
    CAT = ["#3f51b5", "#d6457f", "#e0a020", "#33b3c8"]   # indigo, raspberry, amber, cyan
    C = dict(
        ink="#191919", ink2="#5f5f6b", shade="#ececf2", shade_dark="#cfcfdb", turbospectrum="#191919",
        v120=CAT[0], first_release=CAT[1], v2=CAT[1], v100=CAT[2], v2b=CAT[3],
        interpolated=CAT[0], snapped=CAT[1],
        tpayne=CAT[0], payne=CAT[1], payne_big=CAT[2],
        star_a=CAT[0], star_b=CAT[1],
        student_tf=CAT[1], student_split=CAT[2],
        target="#191919",
    )

# --- labels used across figures
LABEL = dict(first_release="first release (Tomasz)", v2="v2 (C/N/O fix)", v2b="v2b (C/N/O fix + top-up)",
             v100="v1.0.0 (interpolated atmospheres)", v120="v1.2.0 (Balmer-wing fine-tune)")
''')

code(r'''
# ================================================================ setup (no need to edit)
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import cmasher  # registers the cmr.* colormaps
from IPython.display import Image, display

# the deck's colour maps (deck.js MAPS)
for _name, _stops in {
    "deck.heat": [(0, (12, 22, 52)), (.25, (64, 38, 120)), (.5, (160, 40, 200)), (.72, (226, 84, 172)), (.88, (240, 150, 150)), (1, (248, 196, 172))],
    "deck.vel": [(0, (46, 96, 214)), (.25, (132, 166, 236)), (.5, (246, 240, 246)), (.75, (240, 140, 170)), (1, (196, 22, 96))],
}.items():
    if _name not in mpl.colormaps:
        mpl.colormaps.register(LinearSegmentedColormap.from_list(_name, [(v, np.array(c) / 255) for v, c in _stops]))

for f in FONT_FILES:
    font_manager.fontManager.addfont(str(f))
mpl.rcdefaults()
mpl.rcParams.update({
    "font.family": "serif", "font.serif": [FONT_SERIF, "DejaVu Serif"], "axes.formatter.use_mathtext": True,
    **{f"mathtext.{k}": v for k, v in MATH.items()},
    "font.size": FONT_SIZE, "axes.titlesize": TITLE_SIZE, "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE - 1, "ytick.labelsize": FONT_SIZE - 1, "legend.fontsize": LEGEND_FONT,
    "axes.titlelocation": TITLE_LOC, "axes.titlecolor": TITLE_COLOR, "axes.labelcolor": C["ink"],
    "axes.edgecolor": C["ink"], "xtick.color": C["ink"], "ytick.color": C["ink"], "text.color": C["ink"],
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.spines.top": True, "axes.spines.right": True, "axes.grid": GRID,
    "xtick.direction": TICK_DIR, "ytick.direction": TICK_DIR,
    "xtick.top": MIRROR_TICKS, "ytick.right": MIRROR_TICKS,
    "xtick.major.size": MAJOR_LEN, "ytick.major.size": MAJOR_LEN, "xtick.minor.size": MINOR_LEN, "ytick.minor.size": MINOR_LEN,
    "xtick.major.width": MAJOR_W, "ytick.major.width": MAJOR_W, "xtick.minor.width": MINOR_W, "ytick.minor.width": MINOR_W,
    "xtick.minor.visible": MINOR_TICKS, "ytick.minor.visible": MINOR_TICKS, "axes.linewidth": MAJOR_W,
    "lines.linewidth": LINE_W, "lines.markersize": MARKER, "legend.frameon": False,
    "image.cmap": CMAP, "axes.prop_cycle": mpl.cycler(color=CAT),
    "savefig.bbox": "tight", "pdf.fonttype": 42, "figure.dpi": 100,
})
CMAP_OBJ = mpl.colormaps[CMAP]
C["mu"] = [CMAP_OBJ(v) for v in np.linspace(0.2, 0.8, 4)]   # mu = 0.1, 0.4, 0.7, 1.0: ordered -> continuous map
OUT_DIR.mkdir(exist_ok=True)
print(f"style {STYLE!r} -> {OUT_DIR}/")


def _place_legend(fig):
    # put the pending legend_top() legend just above the highest axes element (title, labels) of the final layout
    if getattr(fig, "_legend_top", None) is None:
        return
    handles, ncol = fig._legend_top
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    y1 = max(inv.transform(ax.get_tightbbox(r).corners())[:, 1].max() for ax in fig.axes)
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y1 + LEGEND_GAP), ncol=ncol, frameon=False)
    # thicken only the legend's own handle copies, leaving the plotted lines untouched
    for lh in getattr(leg, "legend_handles", getattr(leg, "legendHandles", [])):
        if lh.get_linestyle() not in ("None", "none") and hasattr(lh, "set_linewidth"):
            lh.set_linewidth(LEGEND_HANDLE_W)
        if hasattr(lh, "set_markeredgewidth"):
            lh.set_markeredgewidth(LEGEND_HANDLE_W)
    fig._legend_top = None


def save(fig, name):
    _place_legend(fig)
    if SAVE:
        fig.savefig(OUT_DIR / f"{name}.png", dpi=DPI_PNG)
        fig.savefig(OUT_DIR / f"{name}.pdf")
        print("saved", OUT_DIR / name)


def title(ax, text, **kw):
    if SHOW_TITLES:
        kw.setdefault("fontstyle", TITLE_STYLE)
        ax.set_title(text, **kw)


def legend_top(fig, axes=(), handles=None, ncol=3):
    # one borderless legend centred above the figure, from the labelled artists of `axes` (or explicit handles)
    if handles is None:
        seen, handles = set(), []
        for ax in axes:
            for h, l in zip(*ax.get_legend_handles_labels()):
                if l not in seen and not l.startswith("_"):
                    seen.add(l); h.set_label(l); handles.append(h)
    fig._legend_top = (handles, ncol)   # drawn by save(), once the layout is final


def no_minor(ax, axis="x"):
    # no minor ticks on a categorical axis
    (ax.xaxis if axis == "x" else ax.yaxis).set_minor_locator(NullLocator())
    ax.tick_params(axis=axis, which="major", length=0)   # category labels need no tick marks


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, float) ** 2)))


def gauss_resolution(y, wl, R):
    # Gaussian instrumental profile of resolving power R on a uniform 0.01 A grid (edge-padded)
    s = wl.mean() / R / 2.3548 / 0.01; h = int(np.ceil(5 * s)); x = np.arange(-h, h + 1)
    k = np.exp(-0.5 * (x / s) ** 2)
    return np.convolve(np.pad(y, (h, h), mode="edge"), k / k.sum(), mode="valid")


def median_filter1d(y, half):
    from numpy.lib.stride_tricks import sliding_window_view
    return np.median(sliding_window_view(np.pad(y, (half, half), mode="edge"), 2 * half + 1), axis=-1)


def binned(x, y, edges):
    # median and 16/84 percentiles of y in bins of x (bins with < 5 points are dropped)
    c, med, lo, hi = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b)
        if m.sum() >= 5:
            c.append(0.5 * (a + b)); q = np.percentile(y[m], [16, 50, 84]); lo.append(q[0]); med.append(q[1]); hi.append(q[2])
    return map(np.asarray, (c, med, lo, hi))


HB_WING = lambda w: ((w > 4830) & (w < 4850)) | ((w > 4875) & (w < 4895))
''')

# ------------------------------------------------------------------ PART 1
md(r"""
---
# Part 1: Final product (v1.2.0)

| | v1.2.0 |
|---|---|
| held-out relative MAE, intensity | **0.82 %** |
| held-out relative MAE, continuum | **0.21 %** |
| validation loss | **3.46e-7** (v1.0.0: 3.84e-7) |
| Hβ-wing wiggles, 8000 K / log g 4.0, μ = 1 | **0.27 %** (v2b: 1.32 %) |

Public on Hugging Face as `mjablonska/TPayne-spice-harps-interp` (tags v1.0.0, v1.1.0, v1.2.0 = main).
11 inputs: Teff, log g, [Fe/H], ξ, [α/Fe], C, N, O, r-, s-process, μ. HARPS range 3780–6910 Å at 0.01 Å.
""")

md(r"""
## 1.1 Emulator vs Turbospectrum at four viewing angles

Hβ region at 8000 K, log g 4.0, [Fe/H] 0. This is the hottest corner of the grid and the referee's test point.
Turbospectrum is black and the emulator is in colour, one curve per μ (offset for clarity), with residuals below. The
zoom on the right shows that the metal lines on the wing are real (they are in Turbospectrum too). It also shows the
residual raw and after convolving both spectra to R = 100,000.
""")
code(r'''
CASE, STAR, ZOOM, R_CONV = "node_8000_4.0", "8000 K, log g 4.0, [Fe/H] 0", (4880.0, 4885.0), 100000.0
ts = np.load(DATA / "hbeta" / "offnode_ts.npz"); em = np.load(DATA / "hbeta" / "offnode_emu_sw_pen1z.npz")
wl = ts[f"{CASE}/wl"]; mus = ts[f"{CASE}/mus"]; m = (wl >= 4800) & (wl <= 4920); w = wl[m]
z = (w >= ZOOM[0]) & (w <= ZOOM[1])

fig = plt.figure(figsize=(FIG_W, FIG_W * 0.46))
gs = fig.add_gridspec(2, 2, width_ratios=[2.3, 1], height_ratios=[3, 1.4], hspace=0.08, wspace=0.16)
a1 = fig.add_subplot(gs[0, 0]); a2 = fig.add_subplot(gs[1, 0], sharex=a1)
b1 = fig.add_subplot(gs[0, 1]); b2 = fig.add_subplot(gs[1, 1], sharex=b1)
for k, mu in enumerate(mus):
    tN = ts[f"{CASE}/ts_N"][k][m].astype(float); eN = (em[f"{CASE}/emu_I"][k] / em[f"{CASE}/emu_C"][k])[m].astype(float)
    col = C["mu"][k % len(C["mu"])]; off = 0.25 * k
    a1.plot(w, eN + off, color=col, lw=THIN_W, label=f"$\\mu$ = {mu:.1f}")
    a1.plot(w, tN + off, color=C["turbospectrum"], lw=THIN_W * 0.5, alpha=0.8)
    a2.plot(w, eN - tN, color=col, lw=THIN_W * 0.8)
    if np.isclose(mu, 1.0):
        rc = gauss_resolution(eN, w, R_CONV) - gauss_resolution(tN, w, R_CONV)
        b1.plot(w[z], tN[z], color=C["turbospectrum"], lw=LINE_W * 0.8, label="Turbospectrum")
        b1.plot(w[z], eN[z], color=C["v120"], lw=LINE_W * 0.6, ls="--", label="emulator")
        b2.plot(w[z], (eN - tN)[z], color=C["ink2"], lw=THIN_W, label="raw")
        b2.plot(w[z], rc[z], color=C["v120"], lw=LINE_W * 0.8, label=f"both at R = {R_CONV / 1000:.0f}k")
a1.axvspan(*ZOOM, color=C["shade_dark"], zorder=0)
a1.set_ylabel("normalised intensity (+offset)")
title(a1, f"{STAR}: Turbospectrum (black), v1.2.0 (colour)")
for a in (a2, b2):
    a.axhline(0, color=C["ink"], lw=0.5); a.set_ylim(-0.04, 0.04); a.set_xlabel(r"wavelength [$\AA$]")
a2.set_ylabel("emu − TS")
title(b1, r"zoom, $\mu$ = 1 (shaded band)")
legend_top(fig, axes=(a1, b1, b2), ncol=4)
plt.setp(a1.get_xticklabels(), visible=False); plt.setp(b1.get_xticklabels(), visible=False)
save(fig, "p1_hbeta_v120"); plt.show()
''')

md(r"""
## 1.2 Release progression

Left: the spurious Hβ-wing structure at the referee's test point (rms of the residual after removing a 2 Å running
median). Right: validation loss of the interpolated-atmosphere releases. v2b was trained on a different grid and
validation set, so it has no point there.
""")
code(r'''
labels = ["v2b\n(C/N/O fix,\nsnapped MARCS)", "v1.0.0\n(interpolated\natmospheres)", "v1.1.0\n(+ Balmer-wing\nfine-tune)",
          "v1.2.0\n(+1M steps,\ncurrent)"]
wiggle = [1.32, 1.04, 0.29, 0.27]       # % ; from figures/spurious_structure_numbers.json and the 1.2.0 eval
val = [np.nan, 3.84, 3.63, 3.46]        # x 1e-7, same interpolated-atmosphere validation packs
x = np.arange(4)
fig, axes = plt.subplots(1, 2, figsize=(FIG_W, FIG_W * 0.37))
ax = axes[0]
ax.bar(x, wiggle, width=0.6, color=[C["v2b"], C["v100"], C["v120"], C["v120"]])
for xi, v in zip(x, wiggle):
    ax.text(xi, v + 0.03, f"{v:.2f} %", ha="center", va="bottom")
ax.set_xticks(x, labels, fontsize=SMALL); ax.set_ylim(0, 1.5); no_minor(ax)
ax.set_ylabel(r"H$\beta$-wing wiggle rms [%]"); title(ax, r"Spurious H$\beta$-wing structure, 8000 K / $\log g$ 4.0, $\mu$ = 1")
ax = axes[1]
ax.plot(x[1:], val[1:], "-o", color=C["v120"])
for xi, v in zip(x[1:], val[1:]):
    ax.text(xi, v + 0.025, f"{v:.2f}", ha="center", va="bottom")
ax.set_xticks(x[1:], labels[1:], fontsize=SMALL); ax.set_xlim(0.5, 3.5); ax.set_ylim(3.3, 4.0); no_minor(ax)
ax.set_ylabel(r"validation loss [$\times10^{-7}$]"); title(ax, "Validation loss (same validation set)")
fig.tight_layout(w_pad=3)
save(fig, "p1_release_progression"); plt.show()
''')

md(r"""
## 1.3 Where the residuals sit (v1.2.0, 4,096 held-out spectra)

Top: rms and mean of the residual in the continuum-normalised spectrum over all held-out spectra, in 5 Å bins.
Bottom: median per-spectrum rms (band = 16–84 %) against Teff, log g, [Fe/H] and μ. The last panel shows the residual
autocorrelation at 0.01, 0.1 and 1 Å lags: errors are correlated over a pixel but almost independent beyond 0.1 Å.
""")
code(r'''
st = np.load(DATA / "heldout_v120" / "heldout_stats.npz")
pn = [str(n) for n in st["param_names"]]
P = {n: st["params"][:, pn.index(n)] for n in ("teff", "logg", "feh", "mu")}
wl = st["wl"]; rr = st["rms_res"]; mr = st["mean_res"]
edges = np.arange(wl[0], wl[-1] + 5.0, 5.0); idx = np.digitize(wl, edges) - 1; nb = len(edges) - 1
cnt = np.bincount(idx, minlength=nb)[:nb]
wl_rms = np.sqrt(np.bincount(idx, weights=rr ** 2, minlength=nb)[:nb] / np.maximum(cnt, 1))
wl_mean = np.bincount(idx, weights=mr, minlength=nb)[:nb] / np.maximum(cnt, 1)
wc = 0.5 * (edges[:-1] + edges[1:]); ok = cnt > 0

fig = plt.figure(figsize=(FIG_W, FIG_W * 0.62))
gs = fig.add_gridspec(2, 5, hspace=0.42, wspace=0.2, width_ratios=[1, 1, 1, 1, 1.15])
ax = fig.add_subplot(gs[0, :])
ax.plot(wc[ok], wl_rms[ok], color=C["v120"], lw=LINE_W * 0.6, label="rms of residual (all held-out spectra)")
ax.plot(wc[ok], wl_mean[ok], color=C["ink"], lw=LINE_W * 0.45, alpha=0.7, label="mean residual (common to all spectra)")
for w0, w1, lab in [(4840, 4885, r"H$\beta$"), (5160, 5190, "Mg b"), (6540, 6590, r"H$\alpha$"), (4280, 4340, "G band")]:
    ax.axvspan(w0, w1, color=C["shade"], zorder=0)
    ax.text(0.5 * (w0 + w1), 0.97, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=SMALL)
ax.axhline(0, color=C["ink2"], lw=0.5)
ax.set_xlim(wl[0], wl[-1]); ax.set_xlabel(r"wavelength [$\AA$]"); ax.set_ylabel("residual, normalised flux")
legend_top(fig, axes=[ax], ncol=2)
title(ax, f"Held-out residuals, v1.2.0 ({len(st['rms_N'])} spectra, median per-spectrum rms {np.median(st['rms_N']):.4f})")

r = st["rms_N"]
panels = [("teff", np.arange(3000, 8251, 250), r"$T_\mathrm{eff}$ [K]"), ("logg", np.arange(-0.75, 5.76, 0.5), r"$\log g$"),
          ("feh", np.arange(-5.0, 1.01, 0.5), "[Fe/H]"), ("mu", np.linspace(0.0, 1.0, 11), r"$\mu$")]
a0 = None
for j, (key, e, lab) in enumerate(panels):
    a = fig.add_subplot(gs[1, j], sharey=a0); a0 = a0 or a; c, med, lo, hi = binned(P[key], r, e)
    if j: a.tick_params(labelleft=False)
    a.fill_between(c, lo, hi, color=C["v120"], alpha=BAND_ALPHA, lw=0)
    a.plot(c, med, "o-", color=C["v120"], ms=MARKER * 0.6, lw=LINE_W * 0.6)
    a.set_xlabel(lab)
    if key == "mu": a.set_xticks([0, 0.5, 1])
    if j == 0: a.set_ylabel("per-spectrum rms")
a0.set_ylim(0, 0.026)
a = fig.add_subplot(gs[1, 4]); a.yaxis.tick_right(); a.yaxis.set_label_position("right"); lags_A = st["lags"] * 0.01
parts = a.violinplot([st["acf"][:, k] for k in range(st["acf"].shape[1])], positions=np.arange(len(lags_A)), showmedians=True, widths=0.7)
for b in parts["bodies"]: b.set_facecolor(C["v120"]); b.set_alpha(0.35)
for k in ("cmedians", "cmins", "cmaxes", "cbars"): parts[k].set_color(C["v120"]); parts[k].set_linewidth(0.8)
no_minor(a); a.set_xticks(np.arange(len(lags_A)), [f"{l:g}" for l in lags_A]); a.set_xlabel(r"lag [$\AA$]"); a.set_ylabel("autocorrelation")
fig.align_ylabels()
save(fig, "p1_heldout_residuals_v120"); plt.show()
print(f"relMAE I {100 * np.mean(st['rel_mae_I']):.2f} %, C {100 * np.mean(st['rel_mae_C']):.2f} %, MAE_N {np.mean(st['mae_N']):.2e}")
''')

md(r"""
## 1.4 Examples: emulator vs held-out Turbospectrum spectra (v1.2.0)

Three spectra the emulator never saw in training, one small figure each, each in one narrow window that shows that
star's lines. Turbospectrum is black and v1.2.0 in colour; both are specific intensity in units of the Turbospectrum
continuum, so continuum errors show too. Below is the residual (emulator − Turbospectrum, same units) and its rms.

Edit `EXAMPLES` to pick other stars or windows; the printout lists all stored examples. Avoid `Mgiant_hi_mu`
(3800 K): it is blanketed by molecules, I/I_cont ≈ 0 everywhere.
""")
code(r'''
EXAMPLES = [  # (stored example, window name, window in Angstrom, short description)
    ("Kgiant_lo_mu", "Mg b", (5165.0, 5175.0), "K giant near the limb"),
    ("Cstar_dwarf", "G band (CH)", (4300.0, 4306.0), "carbon-rich G dwarf"),
    ("hot_hi_mu", "Mg b", (5165.0, 5175.0), "hot metal-poor star"),
]
RESID_LIM = 0.04          # residual panel y-range (fraction of the continuum)
EX_W, EX_H = FIG_W * 0.42, FIG_W * 0.30   # size of each small figure

ex = np.load(DATA / "heldout_v120" / "heldout_examples.npz")
exn = [str(n) for n in ex["param_names"]]; wl0 = ex["wl"]
gp = lambda k, n: float(ex[f"{k}/params"][exn.index(n)])
for k in sorted({f.split("/")[0] for f in ex.files if "/" in f}):
    print(f"{k:14s} Teff {gp(k, 'teff'):5.0f}  log g {gp(k, 'logg'):5.2f}  [Fe/H] {gp(k, 'feh'):+5.2f}  "
          f"C {gp(k, 'c'):+5.2f}  mu {gp(k, 'mu'):.2f}")


def ex_label(k):
    txt = (rf"$T_\mathrm{{eff}}$ = {gp(k, 'teff'):.0f} K, $\log g$ = {gp(k, 'logg'):.1f}, [Fe/H] = {gp(k, 'feh'):+.1f}, "
           rf"$\mu$ = {gp(k, 'mu'):.2f}")
    return txt.replace("= -", "= −")


for n, (k, wname, (a, b), desc) in enumerate(EXAMPLES, 1):
    tsI, tsC, emI = ex[f"{k}/ts_I"], ex[f"{k}/ts_C"], ex[f"{k}/em_I"]
    m = (wl0 >= a) & (wl0 <= b); w = wl0[m]; c = tsC[m]; res = (emI[m] - tsI[m]) / c
    fig, (axS, axR) = plt.subplots(2, 1, figsize=(EX_W, EX_H), sharex=True, gridspec_kw=dict(height_ratios=[2.6, 1], hspace=0.08))
    axS.plot(w, tsI[m] / c, color=C["turbospectrum"], lw=LINE_W * 1.1, label="Turbospectrum")
    axS.plot(w, emI[m] / c, color=C["v120"], lw=LINE_W * 0.7, ls="--", label="emulator v1.2.0")
    axR.plot(w, res, color=C["v120"], lw=THIN_W); axR.axhline(0, color=C["ink2"], lw=0.5)
    axR.text(0.98, 0.9, f"rms {np.sqrt(np.mean(res ** 2)):.4f}", transform=axR.transAxes, ha="right", va="top", fontsize=SMALL,
              bbox=dict(fc=BG, ec="none", alpha=0.85, pad=1.5))
    axS.set_ylim(0, 1.1); axR.set_ylim(-RESID_LIM, RESID_LIM); axR.set_yticks([-RESID_LIM / 2, 0, RESID_LIM / 2])
    axS.set_ylabel(r"$I_\lambda / I_\mathrm{cont}$"); axR.set_ylabel("resid."); axR.set_xlabel(r"wavelength [$\AA$]")
    axR.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    title(axS, f"{desc}, {wname}\n{ex_label(k)}", fontsize=FONT_SIZE)
    legend_top(fig, axes=[axS], ncol=2)
    fig.align_ylabels()
    save(fig, f"p1_heldout_example_{n}"); plt.show()
''')

md(r"""
## 1.5 Is the transformer worth it? TransformerPayne vs The Payne

All models share the same training set (231,237 spectra), the same 4,096 held-out spectra and the same target
(normalised intensity at native 0.01 Å pixels in the 13 science windows). The original Payne architecture (2×300) has
a 3.3× larger median error. Scaling it up to 3×1024 (55M parameters) closes part of the gap but does not catch up.
*Run on the v2b grid.*
""")
code(r'''
RES = DATA / "payne_baseline"
MODELS = [("tpayne", "TransformerPayne", C["tpayne"], "-"),
          ("payne", "The Payne (Ting+ 2019, 2×300)", C["payne"], "--"),
          ("payne_big", "Payne, scaled up (3×1024)", C["payne_big"], "-.")]
R = {k: json.load(open(RES / k / "result.json")) for k, *_ in MODELS}
rmsd = {k: np.load(RES / k / "per_spectrum_rms.npy") for k, *_ in MODELS}
teff = np.load(RES / "P_val.npy")[:, 0]

fig, (axA, axB) = plt.subplots(1, 2, figsize=(FIG_W, FIG_W * 0.42))
for k, lab, c, ls in MODELS:
    x = np.sort(rmsd[k]); y = np.arange(1, x.size + 1) / x.size
    axA.plot(x, y, color=c, ls=ls, label=f"{lab}\nmedian {R[k]['val']['median_rms']:.4f}, {R[k]['n_parameters'] / 1e6:.1f}M params")
axA.set_xscale("log"); axA.set_xlabel("per-spectrum rms of normalised flux"); axA.set_ylabel("fraction of held-out spectra")
axA.axvline(0.01, color=C["ink2"], lw=0.8); axA.text(0.0105, 0.03, "1 %", color=C["ink2"], fontsize=SMALL)
legend_top(fig, axes=[axA], ncol=3); axA.set_ylim(0, 1.05)
title(axA, "Held-out error distribution")
edges = np.arange(3000, 8001, 500); mid = 0.5 * (edges[1:] + edges[:-1])
for k, lab, c, ls in MODELS:
    med = [np.median(rmsd[k][(teff >= a) & (teff < b + (b == 8000))]) for a, b in zip(edges[:-1], edges[1:])]
    axB.plot(mid, med, color=c, ls=ls, marker="o", mec="white", mew=1.2, label=lab)
axB.set_yscale("log"); axB.set_xlabel(r"$T_\mathrm{eff}$ [K]"); axB.set_ylabel("median per-spectrum rms")
title(axB, r"Median error against $T_\mathrm{eff}$")
fig.tight_layout(w_pad=3)
save(fig, "p1_tpayne_vs_payne"); plt.show()
''')

# ------------------------------------------------------------------ PART 2
md(r"""
---
# Part 2: My fixes and attributions

| Who | Contribution |
|---|---|
| **Tomasz** | TransformerPayne architecture; `astro-emulators-toolkit`; the original RAM trainer and PBS wrapper; the first training run; repacking the grid (184,362 training + 1,024 validation spectra) |
| **Maja** | Turbospectrum training grid: the original HARPS grid and every regrid |
| **Maja** | Found and fixed the C/N/O bug: the grid had passed C/N/O as absolute abundances, so it had almost no C/N/O lines and no CH/CN bands. Regrid of 186k rows plus a 50k-row targeted top-up of cool stars, giants and solar [Fe/H] → **v2b** |
| **Maja** | Interpolated MARCS atmospheres instead of nearest-node snapping; 300k-row campaign; 11-input model → **v1.0.0** |
| **Maja** | v2 trainer: on-grid pixel sampling (the original sampled off-grid linear interpolants, which made line cores ~5 % of their depth too shallow); uint16 residency (254 → 127 GB, 4 → 2 GPUs); per-epoch shuffling; resume-safe seeds; 4 validation packs; NaN guard; TF32 + gradient clipping (1.86× faster); 2-GPU data parallel |
| **Maja** | Balmer-wing smoothness fine-tune → **v1.1.0, v1.2.0**; Hugging Face releases |
| **Maja** | Student networks; mixture-of-experts and spectral-SSM experiments (toolkit, mostly uncommitted) |
| **Tomasz** | Fix for the 250 K Teff quantisation in his bundle (found and verified by Maja; who changed the code is not recorded) |

The trainer changes are in Maja's Gadi copy of Tomasz's scripts. They are not merged upstream.
""")

md(r"""
## 2.1 C/N/O fix plus targeted top-up (v2 → v2b)

The 863 validation spectra from the targeted campaign (cool, metal-rich, low-gravity stars) were seen by neither
model in training. v2 was trained on the C/N/O-fixed main campaign only; v2b adds the 50k targeted rows. Shown: median
per-spectrum rms, with bars spanning 16–84 %. v2b is 10–15 % better in every bin.
""")
code(r'''
st_b = np.load(DATA / "heldout_v2b" / "heldout_stats.npz")
st_2 = np.load(DATA / "heldout_v2_on_v2bval" / "heldout_stats.npz")
run_index = np.load(DATA / "v2bval_run_index.npy"); tg = run_index >= 10
pn = [str(n) for n in st_b["param_names"]]
Pb = {n: st_b["params"][:, pn.index(n)] for n in ("marcs_teff", "feh")}
fig, axes = plt.subplots(1, 2, figsize=(FIG_W, FIG_W * 0.36), sharey=True)
for ax, (key, e, lab) in zip(axes, [("marcs_teff", np.array([3000, 4000, 5000, 5500, 6500, 8001]), r"$T_\mathrm{eff}$ (MARCS node) [K]"),
                                    ("feh", np.array([-1.0, -0.5, 0.0, 0.5, 1.01]), "[Fe/H]")]):
    for name, s, col, dx in [(LABEL["v2"], st_2, C["v2"], -0.12), (LABEL["v2b"], st_b, C["v2b"], 0.12)]:
        c, med, lo, hi = binned(Pb[key][tg], s["rms_N"][tg], e)
        ax.errorbar(np.arange(len(c)) + dx, med, yerr=[med - lo, hi - med], fmt="o", color=col, capsize=0, lw=LINE_W * 0.7, label=name)
    fmt = (lambda v: f"{min(v, 8000):.0f}") if key == "marcs_teff" else (lambda v: f"{min(v, 1.0):+.1f}".replace("-", "−"))
    ax.set_xticks(np.arange(len(c)), [f"{fmt(a)}\nto {fmt(b)}" for a, b in zip(e[:-1], e[1:])
                                      if ((Pb[key][tg] >= a) & (Pb[key][tg] < b)).sum() >= 5], fontsize=SMALL)
    ax.set_xlabel(lab); no_minor(ax)
axes[0].set_ylabel("per-spectrum rms\n(targeted rows)"); axes[0].set_ylim(0, None)
legend_top(fig, axes=[axes[0]], ncol=2)
title(axes[0], "Effect of the targeted top-up")
save(fig, "p2_targeted_v2_vs_v2b"); plt.show()
print(f"targeted rows: v2 median {np.median(st_2['rms_N'][tg]):.4f}, v2b {np.median(st_b['rms_N'][tg]):.4f}")
''')

md(r"""
## 2.2 Smoother response to [Fe/H] (first release → v2b)

Each input is scanned in fine steps at four stars. The metric is the largest second difference relative to the
median one, so 1 means perfectly smooth. In the first release the continuum had kinks along [Fe/H] of up to ~100×.
These are gone in v2b. The kinks along ξ remain; §2.3–2.4 remove them.

*Not restyled:* the first-release scan (`smooth_scan_v1.json`) no longer exists locally or on Gadi, so this is the
saved figure.
""")
code(r'''
display(Image(filename=str(DATA / "fig4_smoothness_saved.png"), width=900))
''')

md(r"""
## 2.3 Why the atmospheres had to be interpolated: the ξ step in v2b

Turbospectrum (lines) and the v2b emulator (markers) for both TZ For components at eleven ξ values. The snapped grid switched
the MARCS atmosphere label at ξ = 3.5 km/s (dotted). That puts a 2 % step into the line depths (bottom right) and
continuum steps in the photometry.
""")
code(r'''
vmic = json.load(open(DATA / "vmicro_summary.json"))
STARS = {"tzfor1": ("TZ For A (4896/2.91)", C["star_a"]), "tzfor2": ("TZ For B (6396/3.54)", C["star_b"])}
fig, axes = plt.subplots(2, 2, figsize=(FIG_W, FIG_W * 0.55), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]), layout="constrained")
for star, (_, col) in STARS.items():
    rows = sorted([v for v in vmic if v["star"] == star], key=lambda v: v["vmicro"]); xi = np.array([v["vmicro"] for v in rows])
    for win, ls, mk in [("mgb_5160-5190", "-", "o"), ("fe_6000-6100", "--", "s")]:
        t_ = np.array([v[f"EW_ts_{win}"] for v in rows]); e_ = np.array([v[f"EW_em_{win}"] for v in rows])
        axes[0, 0].plot(xi, t_, ls, color=col); axes[0, 0].plot(xi, e_, mk, color=col, ms=MARKER * 0.7, mec="white", mew=0.5, ls="")
        axes[1, 0].plot(xi, 100 * (e_ - t_) / t_, mk + ls, color=col, ms=MARKER * 0.55, lw=LINE_W * 0.5)
    for line, ls, mk in [("FeI_5171.6", "-", "o"), ("MgI_5172.7", "--", "s")]:
        t_ = np.array([v[f"d_ts_{line}"] for v in rows]); e_ = np.array([v[f"d_em_{line}"] for v in rows])
        axes[0, 1].plot(xi, t_, ls, color=col); axes[0, 1].plot(xi, e_, mk, color=col, ms=MARKER * 0.7, mec="white", mew=0.5, ls="")
        axes[1, 1].plot(xi, 100 * (e_ - t_), mk + ls, color=col, ms=MARKER * 0.55, lw=LINE_W * 0.5)
for a in axes.flat: a.axvline(3.5, color=C["ink2"], lw=0.9, ls=":")
for a in axes[1]: a.axhline(0, color=C["ink2"], lw=0.6); a.set_xlabel(r"$\xi$ [km s$^{-1}$]")
axes[0, 0].set_ylabel(r"equivalent width [$\AA$]"); axes[1, 0].set_ylabel("emulator − TS [%]")
axes[0, 1].set_ylabel("central line depth"); axes[1, 1].set_ylabel("emulator − TS\n[% of continuum]")
fig.legend(handles=[Line2D([], [], color=c, label=l) for l, c in STARS.values()] +
                   [Line2D([], [], color=C["ink"], marker="o", ls="", label="emulator (lines: Turbospectrum)"),
                    Line2D([], [], color=C["ink"], ls="-", label=r"left: Mg b window; right: Fe I 5171.6 $\AA$"),
                    Line2D([], [], color=C["ink"], ls="--", label=r"left: Fe 6000–6100 $\AA$; right: Mg I 5172.7 $\AA$")],
           loc="outside upper center", ncol=3)
fig.align_ylabels()
save(fig, "p2_microturbulence_step"); plt.show()
''')

md(r"""
## 2.4 Interpolated vs snapped MARCS atmospheres

Leave-one-out test: each of ten MARCS nodes is rebuilt from neighbours at twice the grid spacing. In one case the
model is interpolated with `interpol_modeles`; in the other the nearest corner model is used as is (what the old
grid did). Turbospectrum spectra are then computed on each and compared with the true node. Interpolation cuts the
error ~40× in V and ~20× in the normalised spectrum, which is why the training grid was regenerated.
Numbers from `atm_interp_comparison/tables.md`, Table 2 (snapped = median over the eight corners).
""")
code(r'''
nodes = ["M dwarf 3600/5.0", "K dwarf 4500/4.5", "Sun-like 5750/4.5", "F dwarf 6500/4.0", "metal-poor 5250/4.5/−1",
         "metal-poor 6000/4.0/−2", "giant 4000/1.5", "giant 4750/2.5", "giant 5500/2.0", "metal-poor giant 5000/2.0/−1.5"]
dv_interp = np.abs([-29.6, -14.3, -5.3, -8.7, -4.8, -12.7, -15.4, 4.7, -6.1, -2.4])
dv_snap = np.array([292, 420, 229, 183, 275, 205, 386, 358, 255, 301])
rms_interp = np.array([0.57, 0.74, 0.11, 0.08, 0.30, 0.08, 0.45, 0.16, 0.17, 0.18])
rms_snap = np.array([4.40, 4.56, 3.52, 2.69, 3.44, 1.62, 5.14, 4.68, 4.14, 4.28])

fig, axes = plt.subplots(1, 2, figsize=(FIG_W, FIG_W * 0.43), sharey=True)
y = np.arange(len(nodes))[::-1]; h = 0.38
for ax, a, b, xlabel, t in [(axes[0], dv_snap, dv_interp, r"|$\Delta$V| [mmag]  (log)", "Johnson V error"),
                            (axes[1], rms_snap, rms_interp, "line rms [% of continuum]  (log)", "Normalised-spectrum error")]:
    ax.barh(y + h / 2, a, height=h - 0.04, color=C["snapped"], label="nearest MARCS node (snapped)")
    ax.barh(y - h / 2, b, height=h - 0.04, color=C["interpolated"], label="interpolated (interpol_modeles)")
    ax.set_xscale("log"); ax.set_xlabel(xlabel); title(ax, t); no_minor(ax, "y")
axes[0].set_yticks(y, nodes)
legend_top(fig, axes=[axes[0]], ncol=2)
axes[0].text(0.99, 0.02, f"median: {np.median(dv_snap):.0f} vs {np.median(dv_interp):.0f} mmag", transform=axes[0].transAxes, ha="right", color=C["ink2"])
axes[1].text(0.99, 0.02, f"median: {np.median(rms_snap):.1f} % vs {np.median(rms_interp):.2f} %", transform=axes[1].transAxes, ha="right", color=C["ink2"])
save(fig, "p2_atm_interp_vs_snap"); plt.show()
''')

md(r"""
## 2.5 Balmer-wing fine-tune: before and after

Emulator − Turbospectrum at μ = 1 across Hβ at 8000 K / log g 4.0 (wings shaded; zoom on the dark band at right).
Interpolated atmospheres alone left the wiggles at 1.04 %, so they come from the network. A high-pass penalty on
hot-star Balmer wings (weight 1) brings them to 0.27 %. The validation loss also improves, and metal-line windows do
not get worse. (A weight of 7.2 removed the wiggles but grew a smooth +2 % bump instead.)
""")
code(r'''
NAME, ZOOM = "node_8000_4.0", (4880.0, 4885.0)
BA_MODELS = [(LABEL["v2b"] + ", snapped MARCS", DATA / "hbeta_v2b", "offnode_emu.npz", C["v2b"]),
             (LABEL["v100"], DATA / "hbeta", "offnode_emu_p3.npz", C["v100"]),
             (LABEL["v120"], DATA / "hbeta", "offnode_emu_sw_pen1z.npz", C["v120"])]


def mu1_residual(d, emu_file):
    t_ = np.load(d / "offnode_ts.npz"); e_ = np.load(d / emu_file)
    k = int(np.argmin(np.abs(t_[f"{NAME}/mus"] - 1.0))); wl_ = t_[f"{NAME}/wl"]; m_ = (wl_ >= 4800) & (wl_ <= 4920)
    return wl_[m_], t_[f"{NAME}/ts_N"][k][m_].astype(float), (e_[f"{NAME}/emu_I"][k] / e_[f"{NAME}/emu_C"][k])[m_].astype(float)


fig = plt.figure(figsize=(FIG_W, FIG_W * 0.57))
gs = fig.add_gridspec(len(BA_MODELS), 2, width_ratios=[2.4, 1], hspace=0.12, wspace=0.14)
ax0 = None
for i, (label, d, f, c) in enumerate(BA_MODELS):
    w, tN, eN = mu1_residual(d, f); r = eN - tN; wing = HB_WING(w); z = (w >= ZOOM[0]) & (w <= ZOOM[1])
    wig = r - median_filter1d(r, int(round(1.0 / np.median(np.diff(w)))))
    a = fig.add_subplot(gs[i, 0], sharex=ax0, sharey=ax0); ax0 = ax0 or a
    for lo, hi in ((4830, 4850), (4875, 4895)): a.axvspan(lo, hi, color=C["shade"], zorder=0)
    a.axvspan(*ZOOM, color=C["shade_dark"], zorder=0)
    a.plot(w, r, color=c, lw=THIN_W * 0.75); a.axhline(0, color=C["ink"], lw=0.5)
    a.text(0.01, 0.93, f"{label}\nwing rms {100 * rms(r[wing]):.2f} %  (wiggles {100 * rms(wig[wing]):.2f} %)",
           transform=a.transAxes, va="top", fontsize=SMALL, bbox=dict(fc=BG, ec="none", alpha=0.85, pad=1.5))
    a.set_ylim(-0.035, 0.035); a.set_ylabel("emu − TS")
    b = fig.add_subplot(gs[i, 1])
    b.plot(w[z], tN[z], color=C["turbospectrum"], lw=LINE_W * 0.75, label="Turbospectrum")
    b.plot(w[z], eN[z], color=c, lw=LINE_W * 0.6, ls="--", label="emulator"); b.set_ylim(0.3, 0.92)
    if i == 0:
        title(b, f"zoom {ZOOM[0]:.0f}–{ZOOM[1]:.0f} Å")
        title(a, r"H$\beta$ residual, 8000 K / log g 4.0, $\mu$ = 1 (wings shaded)")
    if i < len(BA_MODELS) - 1:
        plt.setp(a.get_xticklabels(), visible=False); plt.setp(b.get_xticklabels(), visible=False)
    else:
        a.set_xlabel(r"wavelength [$\AA$]"); b.set_xlabel(r"wavelength [$\AA$]")
legend_top(fig, handles=[Line2D([], [], color=c, label=l) for l, _, _, c in BA_MODELS] +
           [Line2D([], [], color=C["turbospectrum"], label="Turbospectrum"), Line2D([], [], color=C["ink2"], ls="--", label="emulator (zoom)")], ncol=3)
save(fig, "p2_hbeta_before_after"); plt.show()
''')

md(r"""
## 2.6 Balmer-wing fine-tune across the validation set

"Invented" structure means the emulator's departure from its own 1 Å running median, on pixels where Turbospectrum is
locally flat. Left: all validation rows; middle: hot rows (Teff ≥ 7000 K); right: Hβ wings against Teff. The gain is
large in hot Balmer wings, and the metal-line windows improve slightly too.
""")
code(r'''
SS = {"v2b": (LABEL["v2b"], C["v2b"]), "p3": (LABEL["v100"], C["v100"]), "sw_pen1z": (LABEL["v120"], C["v120"])}
stats = {L: np.load(DATA / "smooth_structure" / L / "smooth_structure_stats.npz") for L in SS}
wins = [str(x) for x in next(iter(stats.values()))["windows"]]
fig, axs = plt.subplots(1, 3, figsize=(FIG_W, FIG_W * 0.33))
x = np.arange(len(wins)); wdt = 0.8 / len(stats)
for i, (L, s) in enumerate(stats.items()):
    lab, col = SS[L]
    pn_ = [str(p) for p in s["param_names"]]; t_ = s["params"][:, pn_.index("teff") if "teff" in pn_ else pn_.index("marcs_teff")]
    hot = t_ >= 7000
    med = [100 * np.nanmedian(s[f"{w}__invented_rms"]) for w in wins]
    med_hot = [100 * np.nanmedian(s[f"{w}__invented_rms"][hot]) for w in wins]
    xo = x + (i - (len(stats) - 1) / 2) * wdt
    axs[0].bar(xo, med, wdt * 0.92, color=col, label=lab); axs[1].bar(xo, med_hot, wdt * 0.92, color=col)
    inv = s["hbeta_wings__invented_rms"]; tb = np.arange(2500, 8251, 250); bi = np.digitize(t_, tb)
    yv = [np.nanmedian(inv[bi == j]) * 100 if (bi == j).sum() >= 5 else np.nan for j in range(1, len(tb))]
    axs[2].plot(0.5 * (tb[1:] + tb[:-1]), yv, color=col, marker="o", ms=MARKER * 0.5, label=lab)
for a, t in zip(axs[:2], ("all validation rows", r"hot rows ($T_\mathrm{eff} \geq 7000$ K)")):
    a.set_xticks(x); a.set_xticklabels([w.replace("_", " ") for w in wins], rotation=30, ha="right", fontsize=SMALL)
    a.set_ylabel("median invented rms [%]"); title(a, t, fontsize=FONT_SIZE); no_minor(a)
legend_top(fig, axes=[axs[0]], ncol=3)
axs[2].set_xlabel(r"$T_\mathrm{eff}$ [K]"); axs[2].set_ylabel(r"H$\beta$ wings [%]"); axs[2].set_ylim(bottom=0)
title(axs[2], r"H$\beta$ wings vs $T_\mathrm{eff}$", fontsize=FONT_SIZE)
fig.tight_layout()
save(fig, "p2_spurious_structure_validation"); plt.show()
''')

# ------------------------------------------------------------------ PART 3
md(r"""
---
# Part 3: Student networks

Goal: a smaller network distilled from the TransformerPayne teacher, to make the many-element SPICE syntheses cheaper.
Students are trained online on teacher outputs at random parameters and wavelengths.

- **Transformer students**: the same architecture, smaller (d = width, L = layers). They are trained on the rectified
  (continuum-normalised) flux.
- **Patch-16**: each token predicts 16 neighbouring pixels at once, which needs 24× fewer operations per pixel.
- **Split students**: the continuum comes from a small MLP and the lines from a patch transformer, because the line
  and continuum terms were competing in a single loss.

Errors are relative to the teacher, not to Turbospectrum. The bar for science fits is ~0.1 % of the continuum; HARPS
noise is ~0.6 %. None of the transformer students reaches either, even with 1M training steps.
""")
code(r'''
S = DATA / "student_reports"


def fid(name):
    r = json.load(open(S / name / "report.json"))
    return r["fidelity_vs_teacher"]["rectified_linear_rms"] if "fidelity_vs_teacher" in r else r["fidelity"]["rms"]


ROWS = [  # label, run, colour, region, cost
    ("Transformer d192 L4", "distill_d192_L4_rect", C["student_tf"], "full grid", "1.5× fewer ops/pixel"),
    ("Patch-16 transformer, 1M steps", "v2b_d192_L4_patch16_rect_dw4_1M", C["student_tf"], "full grid", "24× fewer ops/pixel"),
    ("Split: lines-only patch-16, 1M", "v2b_split_lines_d192_L4_p16_1M_full", C["student_split"], "full grid", "24× fewer ops/pixel"),
    ("Split: lines-only patch-16, d192 L4", "v2b_split_lines_FGK_d192_L4_p16_1M", C["student_split"], "FGK box", "24× fewer ops/pixel"),
    ("Split: lines-only patch-16, d256 L6", "v2b_split_lines_FGK_d256_L6_p16_1M", C["student_split"], "FGK box", "9× fewer ops/pixel"),
]
vals = np.array([fid(r[1]) for r in ROWS]) * 100
yy = np.arange(len(ROWS))[::-1]
fig, ax = plt.subplots(figsize=(FIG_W, FIG_W * 0.36))
ax.barh(yy, vals, height=0.62, color=[r[2] for r in ROWS])
for yi, v, r in zip(yy, vals, ROWS):
    ax.text(v * 1.05, yi, f"{v:.2f} %  ·  {r[3]}  ·  {r[4]}", va="center", fontsize=SMALL)
ax.set_yticks(yy, [r[0] for r in ROWS]); ax.set_xscale("log"); ax.set_xlim(0.08, 12)
ax.set_xticks([0.1, 0.3, 1, 3], ["0.1", "0.3", "1", "3"])
ax.axvline(0.1, color=C["target"], lw=1.2, ls="--"); ax.text(0.104, yy[0] + 0.6, r"science target $\sim$0.1 %", fontsize=SMALL, va="bottom")
ax.axvline(0.6, color=C["ink2"], lw=1.2, ls=":"); ax.text(0.62, yy[0] + 0.6, r"HARPS noise $\sim$0.6 %", color=C["ink2"], fontsize=SMALL, va="bottom")
ax.set_xlabel("student − teacher, rms of rectified flux [% of continuum]  (log)"); no_minor(ax, "y")
title(ax, "Distilled transformer students vs the teacher", pad=26)
save(fig, "p3_students"); plt.show()
for r, v in zip(ROWS, vals):
    print(f"{r[0]:40s} {v:.2f} %")
''')

md(r"""
### Takeaways
- Shrinking the transformer costs accuracy fast. The best plain student (d192 L4) is at 1.6 % but saves only 1.5× in
  compute.
- Patching (16 pixels per token) gives the 24× compute saving, but the error stays at 1.6–2.4 % over the full grid.
- Splitting continuum and lines helps. Restricting to the FGK box helps more: 0.71 % with a wider student, but that
  only saves 9×.
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "emulator_talk_figures.ipynb")
print("wrote emulator_talk_figures.ipynb with", len(cells), "cells")
