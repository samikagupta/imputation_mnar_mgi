"""The paper's Figures 1a and 2 (the ESS Russia analysis) -> paper_images/ (PNG, 200 dpi).

fig1a_skip_rates_russia      share of respondents who skip the ESS income question (refused,
                             don't know or no answer), for ten countries and all 22 pooled,
                             from the raw ESS file
fig2_groupwise_vs_subgroup   W1 of Russia's rebuilt income distribution, mean over the
                             replicates of the ESS country experiment: MICE, and NARFCS-delta and
                             MGI told Russia's own value ("moderate"). Reads the results of
                             project/experiments/alpha1_direction/run_ess_focus_country.py and
                             run_ess_focus_narfcs.py.
Also imported by project/notebooks/ess_russia.ipynb, which recomputes both figures itself.
Run: python tools/make_ess_story_figs.py
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "project"))
from src import ess  # noqa: E402

IMG = PAPER = os.path.join(ROOT, "paper_images")
RUNS = os.path.join(ROOT, "project/experiments/alpha1_direction/outputs")
COUNTRIES = ["PT", "GR", "ES", "IL", "HU", "CH", "UA", "DE", "RU", "BE"]
NAMES = {"BE": "Belgium", "CH": "Switzerland", "DE": "Germany", "ES": "Spain", "GR": "Greece",
         "HU": "Hungary", "IL": "Israel", "PT": "Portugal", "RU": "Russia", "UA": "Ukraine"}

# ---- palette (dataviz reference instance, light mode)
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID_C, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
ORANGE = "#eb6834"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID_C, "grid.linewidth": 0.8,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "legend.frameon": False, "legend.fontsize": 8.5,
})


# paper figures: bold, darker text (Arial; Helvetica Neue has no bold face installed here)
BOLD_RC = {"font.sans-serif": ["Arial"], "font.weight": "bold", "axes.labelweight": "bold",
           "xtick.color": INK2, "ytick.color": INK2}


def save(fig, name, out=IMG):
    os.makedirs(out, exist_ok=True)
    exts = ("png",) if out == PAPER else ("png", "pdf")          # paper_images holds PNGs only
    for ext in exts:
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".{" + ",".join(exts) + "}"))


def ci95(x):
    return stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


# ------------------------------------------------------------------ Figure 1a (real data)
def fig1a_rows():
    """Skip rate (%) of the income question for the ten countries, sorted, and all 22 pooled."""
    full = ess.load_ess_frame()
    rate = full.groupby("subgroup")["R_Y"].mean() * 100
    rows = [{"name": NAMES[c], "rate": rate[c]} for c in sorted(COUNTRIES, key=lambda c: -rate[c])]
    rows.append({"name": "All 22 countries", "rate": full["R_Y"].mean() * 100})
    for r in rows:
        print(f"  {r['name']:17s} skip {r['rate']:5.1f}%")
    return rows


def country_rows(ax, rows, fontsize=9.5, label_color=None):
    """Country rows (sorted by skip rate) + a separated 'All 22 countries' row; same in 1a and 1b."""
    n = len(rows) - 1
    ys = list(range(n)) + [n + 0.7]
    ax.axhline(n - 0.15, color=AXIS, lw=0.8, zorder=0)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["name"] for r in rows], fontsize=fontsize)
    for lbl in ax.get_yticklabels():
        if label_color:
            lbl.set_color(label_color)
        if lbl.get_text() in ("Russia", "All 22 countries"):
            lbl.set_color(INK)
    ax.set_ylim(ys[-1] + 0.6, -0.6)                     # first row on top
    return ys


# bar colours: (country bars, Russia bar, all-22 bar); orange = "skipped"
ORANGE_DARK, ORANGE_LIGHT = "#a8461c", "#f5b08f"
FIG1A_STYLES = {"_russia": (ORANGE_LIGHT, ORANGE, ORANGE_DARK)}   # Russia emphasised


def fig1a(rows, suffix=""):
    with plt.rc_context(BOLD_RC):
        _fig1a(rows, suffix)


def _fig1a(rows, suffix):
    c_country, c_russia, c_total = FIG1A_STYLES[suffix]
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ys = country_rows(ax, rows, fontsize=16.5, label_color=INK2)
    for y, r in zip(ys, rows):
        col = c_total if r["name"].startswith("All") else c_russia if r["name"] == "Russia" else c_country
        ax.barh(y, r["rate"], height=0.68, color=col, zorder=2)
        ax.text(r["rate"] + 0.8, y, f"{r['rate']:.0f}%", va="center", ha="left", fontsize=16, color=INK2)
    ax.set_xlim(0, 64)
    ax.set_xticks([0, 20, 40, 60])
    ax.tick_params(axis="x", labelsize=15.5)
    ax.set_xlabel("Skip the income question (%)", fontsize=16.5)
    save(fig, "fig1a_skip_rates" + suffix, PAPER if suffix == "_russia" else IMG)


# ------------------------------------------------------------------ Figure 2 (evaluation)
# Same replicates for every arm. Groupwise = one value for the whole income column (+0.015 per
# decile, what the pooled 22-country data support); printed, not drawn. Subgroup = the country's
# own value, the expert's answer "moderate" with the sign from the data.
ARMS = [("MICE", "A", "MICE"),
        ("grp_MGI", "B", "MGI_column_pooled"), ("grp_NARFCS", "B", "NARFCS_column_pooled"),
        ("sub_MGI", "A", "moderate"), ("sub_NARFCS", "B", "NARFCS_moderate")]
SHOWN = [("MICE", "MICE\n(assumes MAR)", AXIS),
         ("sub_NARFCS", "NARFCS\n{own}", MUTED),
         ("sub_MGI", "MGI\n{own}", ORANGE)]


def fig2g_data(countries=("RU", "HU")):
    src = {"A": json.load(open(os.path.join(RUNS, "ess_focus_country.json"))),
           "B": json.load(open(os.path.join(RUNS, "ess_focus_narfcs.json")))}
    out = {}
    for c in countries:
        v = {k: np.array([r[arm][c]["w1"] for r in src[f]["per_rep"]]) for k, f, arm in ARMS}
        out[c] = v
        print(f"  {c}: " + " | ".join(f"{k} {x.mean():.3f}±{ci95(x):.3f}" for k, x in v.items())
              + f" | subgroup MGI beats MICE {int((v['sub_MGI'] < v['MICE']).sum())}/32,"
                f" beats groupwise MGI {int((v['sub_MGI'] < v['grp_MGI']).sum())}/32")
    return out


def fig2g(data, countries, name):
    if len(countries) == 1:      # paper figure: bold text
        with plt.rc_context(BOLD_RC):
            return _fig2g(data, countries, name)
    return _fig2g(data, countries, name)


def _fig2g(data, countries, name):
    one = len(countries) == 1
    fig, axes = plt.subplots(1, len(countries), figsize=(6.4 if one else 9.0, 3.1 if one else 4.0), sharey=True,
                             squeeze=False)
    axes = axes[0]
    top = max(data[c][k].mean() for c in countries for k, _, _ in SHOWN)
    for ax, c in zip(axes, countries):
        own = f"{NAMES[c]}'s\nown value" if one else f"{NAMES[c]}'s own value"
        for i, (k, lab, col) in enumerate(SHOWN):
            m = data[c][k].mean()
            ax.bar(i, m, width=0.58, color=col, zorder=2)
            ax.text(i, m + top * 0.015, f"{m:.3f}", ha="center", va="bottom", fontsize=15.5 if one else 9,
                    color=INK if k == "sub_MGI" else INK2)
        ax.set_xticks(range(len(SHOWN)))
        ax.set_xticklabels([lab.format(own=own) for _, lab, _ in SHOWN], fontsize=15.5 if one else 9,
                           color=INK2)
        if one:
            ax.tick_params(axis="y", labelsize=15)
            ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.6, len(SHOWN) - 0.4)
        if not one:
            ax.set_title(NAMES[c], fontsize=10.5)
    axes[0].set_ylim(0, top * 1.12)
    if one:
        axes[0].set_ylabel("Error (W1)\nlower is better", fontsize=16)
    else:
        axes[0].set_ylabel("Error in the country's income distribution (W1)\nlower is better")
    maxci = max(ci95(data[c][k]) for c in countries for k, _, _ in SHOWN)
    print(f"  {name}: 95% intervals within ±{np.ceil(maxci * 100) / 100:.2f} (for the caption)")
    save(fig, name, PAPER if one else IMG)


if __name__ == "__main__":
    print("Figure 1a (real data):")
    fig1a(fig1a_rows(), "_russia")
    print("Figure 2 (ESS country experiment): MICE vs Russia's own value")
    fig2g(fig2g_data(["RU"]), ["RU"], "fig2_groupwise_vs_subgroup")
