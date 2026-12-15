"""Compare cross-entropy of the five Track F runs on Italian dev and frozen English L2.

Colour shows English replay (orange 0%, blue 20%), line style shows peak LR (solid 1x,
dashed 0.25x). C2, the data-order replicate of C, is drawn as dots on top of C.
Values are the in-training evaluations (first 128 x 2048 targets of each split), so the final
Italian values differ slightly from the 512-sequence dev and test results in the report.

    python scripts/plot_ce_comparison.py --out reports/track_f/ce_comparison.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

from plot_adaptation import plt, read, reconcile

ORANGE, BLUE, INK, MUTED = "#f47230", "#257de0", "#191919", "#666666"
DASH = (0, (4, 1.6))
DECAY_START = 4882 * 163_840 / 1e6  # update where the linear LR decay begins, same in every run
# arm: (run directory, legend label, line style)
ARMS = {
    "A": ("it_cpt_1b_A_it", "A: no replay, 1× LR", dict(color=ORANGE, ls="-")),
    "D": ("it_cpt_1b_D_it_lr0p25x", "D: no replay, 0.25× LR", dict(color=ORANGE, ls=DASH)),
    "B": ("it_cpt_1b_B_replay20", "B: 20% replay, 1× LR", dict(color=BLUE, ls="-")),
    "C": ("it_cpt_1b_C_replay20_lr0p25x", "C: 20% replay, 0.25× LR", dict(color=BLUE, ls=DASH)),
    "C2": ("it_cpt_1b_C2_replay20_lr0p25x_order1338", "C2: C with another data order",
           dict(color=INK, ls="none", marker="o", ms=2.6, markevery=(1, 3))),
}
PANELS = (("validation_it", "Italian (held-out dev)"), ("validation", "English (frozen L2 validation)"))


def end_label(ax, x, y, text, dy=0.0):
    """Label a line end; dy (points) separates close labels, with a thin leader line."""
    ax.annotate(text, (x, y), xytext=(9, dy), textcoords="offset points", va="center", fontsize=8.5,
                color=INK, annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=.6, shrinkA=0, shrinkB=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("reports/track_f/ce_comparison.png"))
    args = parser.parse_args()

    curves = {}
    for arm, (run, _, _) in ARMS.items():
        rows = read(args.runs_dir / run)
        for event, _ in PANELS:
            series = reconcile([r for r in rows if r.get("event") == event])
            curves[arm, event] = ([r["tokens"] / 1e6 for r in series], [r["loss"] for r in series])

    plt.rcParams.update({"font.size": 9.5, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#bbbbbb"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained")
    inset = axes[0].inset_axes([.42, .30, .42, .48])
    for ax, event in ((axes[0], "validation_it"), (inset, "validation_it"), (axes[1], "validation")):
        for arm, (_, label, style) in ARMS.items():
            ax.plot(*curves[arm, event], lw=1.8, label=label, **style)
        if ax is not axes[0]:  # in the Italian panel the zoom box shows it
            ax.axvline(DECAY_START, color=MUTED, lw=.8, alpha=.55)
        ax.grid(alpha=.22, lw=.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax, (event, title) in zip(axes, PANELS):
        base = curves["A", event][1][0]
        ax.axhline(base, color=MUTED, ls=":", lw=1.1)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set(xlabel="Adaptation tokens (millions)", xlim=(0, 1000))
    axes[0].set_ylabel("Cross-entropy (nats/token), lower is better")
    axes[0].text(990, 4.238 + .03, "base model 4.24", ha="right", va="bottom", fontsize=8.5, color=MUTED)
    axes[1].text(780, 2.7997 - .03, "base model 2.80", ha="right", va="top", fontsize=8.5, color=MUTED)
    axes[0].set_ylim(1.8, 4.45)
    axes[1].set_ylim(2.6, 4.9)
    axes[1].text(DECAY_START - 8, 4.87, "LR decay starts", ha="right", va="top", fontsize=8.5, color=MUTED)
    inset.text(DECAY_START + 4, 2.147, "LR decay starts", va="top", fontsize=8, color=MUTED)

    # The Italian curves nearly overlap at full scale, so the inset enlarges the last part of training.
    inset.set(xlim=(700, 1000), ylim=(1.94, 2.15), xticks=(700, 800, 900, 1000), yticks=(1.95, 2.0, 2.05, 2.1, 2.15))
    inset.tick_params(labelsize=8)
    inset.set_title("Zoom: last 300M tokens", loc="left", fontsize=8.5, color=MUTED)
    axes[0].indicate_inset([700, 1.94, 300, .21], edgecolor=MUTED, alpha=.6)

    def last(arm, event):
        """Line end and its label; C and C2 end together, so they share one label."""
        (xs, ys), y2 = curves[arm, event], curves["C2", event][1][-1]
        if arm != "C":
            return xs[-1], ys[-1], f"{arm}  {ys[-1]:.2f}"
        values = dict.fromkeys((f"{ys[-1]:.2f}", f"{y2:.2f}"))
        return xs[-1], ys[-1], f"C, C2  {', '.join(values)}"

    for arm, dy in (("C", 0), ("D", 5), ("B", -5), ("A", 0)):
        end_label(inset, *last(arm, "validation_it"), dy)
    for arm in ("A", "D", "B", "C"):
        end_label(axes[1], *last(arm, "validation"))

    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    fig.savefig(args.out, dpi=200)
    print(f"wrote {args.out}")
    for (arm, event), (_, loss) in curves.items():
        print(f"{arm:3s} {event:14s} start {loss[0]:.4f} final {loss[-1]:.4f}")


if __name__ == "__main__":
    main()
