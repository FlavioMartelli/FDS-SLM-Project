"""Plot Track F adaptation runs: training CE, Italian dev CE and frozen English L2 CE.

Several run directories can be overlaid for a controlled comparison, e.g.
    python scripts/plot_adaptation.py runs/it_cpt_noreplay runs/it_cpt_replay20 --out runs/it_compare.png
The step-0 evaluation of each run is the unmodified base model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(run: Path) -> list[dict]:
    rows = []
    for line in (run / "metrics.jsonl").read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def reconcile(series: list[dict]) -> list[dict]:
    """Drop rows superseded by a resume. metrics.jsonl keeps the log of an interrupted segment;
    after a resume from an earlier checkpoint the replayed steps are logged again. When a row's
    step is not after the last kept step, the kept rows from that step on belong to the abandoned
    segment and are dropped, so each step is plotted once, from the segment that continued."""
    kept: list[dict] = []
    for row in series:
        while kept and kept[-1]["step"] >= row["step"]:
            kept.pop()
        kept.append(row)
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=None, help="Default: <first run>/adaptation.png")
    args = parser.parse_args()
    out = args.out or args.runs[0] / "adaptation.png"

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), layout="constrained")
    for run in args.runs:
        rows = read(run)
        train = reconcile([r for r in rows if r.get("event") == "train"])
        it = reconcile([r for r in rows if r.get("event") == "validation_it"])
        en = reconcile([r for r in rows if r.get("event") == "validation" and r.get("split") == "english_l2_frozen"])
        label = run.name
        axes[0].plot([r["tokens"] / 1e6 for r in train], [r["loss"] for r in train], linewidth=1, label=label)
        line, = axes[1].plot([r["tokens"] / 1e6 for r in it], [r["loss"] for r in it], marker=".", label=label)
        axes[2].plot([r["tokens"] / 1e6 for r in en], [r["loss"] for r in en], marker=".",
                     color=line.get_color(), label=label)
        for ax, series in ((axes[1], it), (axes[2], en)):
            base = next((r for r in series if r["step"] == 0), None)
            if base:
                ax.axhline(base["loss"], color=line.get_color(), linestyle=":", alpha=.6)
    titles = ("Training CE (Italian + replay mixture)", "Italian dev CE (dotted: base model)",
              "Frozen English L2 CE (dotted: base model)")
    for ax, title in zip(axes, titles):
        ax.set(title=title, xlabel="Adaptation tokens (millions)", ylabel="Cross entropy (nats/token)")
        ax.grid(alpha=.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncols=min(len(args.runs), 3), fontsize=9)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
