"""Plot verified v2.1 results alongside the locked v2.0 reference."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "benchmarks/pxd_world_v21_dft1616"
INK, MUTED, LINE = "#122F40", "#486571", "#DEE8EB"
TEAL, AMBER = "#00766E", "#B1501F"
MODELS = (
    ("converged", "World v2.1 · SCF", TEAL),
    ("frozen_trial", "World v2.1 · trial", AMBER),
    ("v20", "World v2.0 · SCF", "#4E6879"),
    ("edengnn", "EdenGNN", "#875B98"),
    ("pxd_dft1616", "Bridge DFT-1616", "#375AB0"),
)
COLUMNS = (
    ("bench578_ref_pct", "578 reference", ".4f"),
    ("bench578_pert_pct", "578 perturbed", ".4f"),
    ("pert100_pct", "Pert100", ".4f"),
    ("mae_band_meV", "Raw", ".2f"),
    ("mae_aligned_meV", "Aligned", ".2f"),
)


def plot(root):
    report = json.loads((root / "summary.json").read_bytes())
    data = (root / "metrics.json").read_bytes()
    assert sha256(data).hexdigest() == report["file_sha256"]["metrics.json"]
    train = json.loads(data)
    assert train["checkpoint_sha256"] == report["sha256"]
    results = {**report["summary"], "v20": report["v20_reference"]["converged"]}
    scf = results["converged"]
    basis = report["basis"]
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
        "axes.labelcolor": MUTED, "axes.edgecolor": "#A7BEC6", "axes.titlepad": 16,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0,
        "ytick.major.size": 0, "axes.axisbelow": True, "grid.color": LINE,
    })
    fig = plt.figure(figsize=(15.6, 9.25), facecolor="white")
    fig.text(.048, .93, "PxD-World v2.1   /   DFT-1616", fontsize=23, weight="bold")
    fig.text(.048, .885, f"Frozen EquiformerV3 OMat24   •   {basis['n_shells']} orthogonal PAW shells"
             f"   •   {basis['cutoff_A']:.1f} Å cutoff   •   0 trainable density decoder parameters",
             color=MUTED, fontsize=11.5)
    fig.text(.954, .933, f"{scf['scf_converged_count']:,} / {report['n_grid']:,} grids converged",
             fontsize=14, ha="right", color=TEAL, weight="bold")
    fig.text(.954, .885, f"Mean SCF iterations    {scf['scf_iters_mean']:.2f}",
             fontsize=11.5, ha="right", color=MUTED)
    gs = fig.add_gridspec(1, 2, left=.078, right=.952, top=.772, bottom=.555,
                          wspace=.20, width_ratios=[1, 1.33])
    fit, val = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    fit.set_title("A    Neutral projection on 20 training crystals", loc="left", weight="bold")
    audit = report["projection_audit_pct"]
    ks = sorted(map(int, audit))
    values = [audit[str(k)]["neutral_pct"] for k in ks]
    fit.grid(axis="y")
    colors = [TEAL if k == basis["n_shells"] else "#7192A5" for k in ks]
    fit.bar(range(len(ks)), values, color=colors, width=.63)
    for i, value in enumerate(values):
        fit.text(i, value + max(values)*.035, f"{value:.3f}%", color=colors[i],
                 ha="center", weight="bold", size=10)
    fit.set(xticks=range(len(ks)), xticklabels=["3 (v2.0)", "6", "8 (v2.1)", "10", "12"],
            ylim=(0, max(values)*1.18), xlabel="Radial shells", ylabel="Full-grid density error (%)")

    val.set_title("B    Held-out voxels on 1,616 training crystals", loc="left", weight="bold")
    val.grid(axis="y")
    rows = train["history"]
    epochs = [r["epoch"] for r in rows]
    for key, label, color in (("val_trial_pct", "Frozen trial", AMBER),
                              ("val_uniform_pct", "Converged SCF", TEAL)):
        val.plot(epochs, [r[key] for r in rows], color=color, lw=2.2, label=label)
    val.scatter(report["epoch"], report["val_uniform_pct"], color=INK,
                label=f"Selected epoch {report['epoch']}", s=34, zorder=5)
    val.set(xlim=(0, max(epochs)+.8), xlabel="Epoch", ylabel="Validation density error (%)")
    val.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True, prune="lower"))
    val.legend(loc="upper right", frameon=False, ncol=3, fontsize=10, handlelength=1.6)
    lo, hi = val.get_ylim()
    val.set_ylim(max(0., lo), hi + .21 * (hi - lo))

    fig.text(.048, .424, "C    Blind density errors (%)", weight="bold", fontsize=14)
    fig.text(.660, .424, "D    Band MAE on 10 H-free crystals (meV)", weight="bold", fontsize=14)
    metrics = fig.add_gridspec(1, 5, left=.17, right=.957, top=.358, bottom=.135, wspace=.19)
    for j, (key, label, fmt) in enumerate(COLUMNS):
        ax = fig.add_subplot(metrics[j])
        vals = [results[name][key] for name, _, _ in MODELS]
        # Labels occupy a fixed column so near-identical errors stay legible.
        group = COLUMNS[:3] if j < 3 else COLUMNS[3:]
        bound = max(results[name][metric] for name, _, _ in MODELS for metric, _, _ in group)
        for i, (value, (_, name, color)) in enumerate(zip(vals, MODELS)):
            ax.barh(i, value/bound, color=color, height=.44)
            if j == 0:
                ax.text(-.10, i, name, color=color, va="center", ha="right", weight="bold")
            ax.text(1.64, i, format(value, fmt), va="center", ha="right", fontsize=10.5,
                    weight="bold" if value == min(vals) else "normal")
        if j == 1:
            ax.axvline(.65/bound, color=INK, linestyle=(0, (2, 2)), lw=1.2)
            ax.text(.65/bound, 4.9, "0.65% target", color=INK, ha="center", va="top", fontsize=9)
        ax.set(xlim=(0, 1.69), ylim=(4.5, -.5))
        ax.set_title(label, loc="left", fontsize=11, color=MUTED, pad=8)
        ax.axis("off")
    fig.text(.048, .049, "Lower is better. Bold values mark column minima. Bars share a scale within each panel. "
             "Pert100 is a subset of the 578 perturbed crystals.",
             color=MUTED, fontsize=10.5)
    fig.text(.048, .021, "VASP 6.3.2   •   ICHARG = 11   •   Shared ICHARG = 12 atomic PAW occupancies   •   "
             "Aligned MAE removes each crystal’s mean shift for states at or above E$_F$ − 4 eV.",
             color=MUTED, fontsize=10.5)
    fig.savefig(root / "comparison.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT)
    plot(parser.parse_args().directory)
