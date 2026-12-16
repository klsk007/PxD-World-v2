"""One-page view of the paired benchmark, using only verified result files."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/pxd_world_v2_dft1616"
INK = "#142d3b"
MUTED = "#486472"
TEAL = "#007a76"
OCHRE = "#b94b20"
COLORS = [TEAL, OCHRE, "#4058ab", "#9673a6"]
MODELS = ["converged", "frozen_trial", "pxd_dft1616", "edengnn"]
LABELS = ["World v2 · SCF", "World v2 · frozen", "Bridge DFT-1616", "EdenGNN"]


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def main():
    s, train, bench, bands = map(read, ("summary", "metrics", "bench500", "bands"))
    assert all(item["checkpoint_sha256"] == s["sha256"] for item in (train, bench, bands))
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": "#acc0c6", "axes.spines.right": False, "axes.spines.top": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.axisbelow": True, "grid.color": "#dbe4e6", "axes.labelpad": 8, "axes.titlepad": 15,
    })
    fig = plt.figure(figsize=(13.3, 8.5))
    fig.text(.055, .928, "PxD-World v2   /   DFT-1616", fontsize=22, weight="bold")
    fig.text(.055, .885, "Frozen EquiformerV3 OMat24     •     3 analytical PAW-calibrated shells     •     0 density readout parameters",
             color=MUTED, fontsize=11)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.32], left=.08, right=.949, top=.78, bottom=.155,
                          hspace=.63, wspace=.42)
    tr, rho, band = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    tr.set_title("A    Held-out probes", loc="left", weight="bold")
    tr.grid(axis="y")
    t = train["history"]
    x = [row["epoch"] for row in t]
    y = [row["val_uniform_pct"] for row in t]
    tr.plot(x, y, "o-", color=TEAL, ms=4, lw=2)
    best = train["best_epoch"]
    tr.scatter(best, y[best-1], color=INK, s=45, zorder=4)
    tr.annotate(f"Best  {min(y):.3f}%", (best, min(y)), xytext=(0, 16), textcoords="offset points", ha="right")
    tr.set(xlim=(.6, 16.4), xticks=[1, 4, 8, 12, 16], xlabel="Epoch", ylabel="Mean error (%)")
    tr.margins(y=.13)
    rho.set_title("B    Full grids on 578 perturbed crystals", loc="left", weight="bold")
    rho.grid(axis="x")
    for j, (key, label, color) in enumerate(zip(MODELS, LABELS, COLORS)):
        y = np.array([r[key]["perturbed_pct"] for r in bench["cases"]])
        q1, q3 = np.percentile(y, [25, 75])
        rho.plot([q1, q3], [-j]*2, lw=7, color=color, alpha=.34, solid_capstyle="round")
        rho.plot(y.mean(), -j, "o", color=color, ms=7)
    rho.set(yticks=np.arange(-3, 1), yticklabels=["Eden", "Bridge", "Frozen", "SCF"],
            ylim=(-3.5, .5), xlabel="Density error (%)    ·    mean and middle 50%")
    rho.set_xlim(left=0)
    band.set_title("C    NSCF bands on 10 H-free crystals", loc="left", weight="bold")
    cases = sorted(bands["cases"], key=lambda r: r["metrics"]["converged"]["mae_band_meV"])
    ticks = np.arange(len(cases))
    band.grid(axis="x")
    for j in range(0, len(cases), 2):
        band.axhspan(j-.5, j+.5, color="#f2f6f7", zorder=-2)
    for j, (key, label, c, marker) in enumerate(zip(MODELS, LABELS, COLORS, ("o", "D", "s", "^"))):
        y = [r["metrics"][key]["mae_band_meV"] for r in cases]
        band.scatter(y, ticks+(j-1.5)*.17, label=label, marker=marker, color=c, s=40, lw=.4, edgecolor="white")
    band.set(yticks=ticks, yticklabels=[r["formula"] for r in cases], xlabel="Band MAE vs VASP SCF (meV)",
             ylim=(9.5, -1.8))
    band.set_xlim(left=0)
    band.legend(loc="upper center", frameon=False, ncol=2, fontsize=9.5, columnspacing=1.3, handletextpad=.4)
    fig.text(.055, .042, "VASP 6.3.2   /   ICHARG = 11   /   Same atomic PAW occupancies for all four models.   "
             "Raw eigenvalue errors use all reference states at or above E$_F$ − 4 eV.", color=MUTED, fontsize=9.5)
    fig.savefig(ROOT / "comparison.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
