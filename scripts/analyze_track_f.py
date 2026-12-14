"""Apply the pre-registered Track F decision rules to the final evaluations.

Inputs (all produced earlier, nothing is re-scored here):
  * the summary JSON of scripts/summarize_track_f.py (all metrics of base/A/B/C/C2/D), and
  * the per-sequence losses of scripts/paired_loss_noise.py on the Italian dev and test splits.

Outputs PREFIX.json and PREFIX.md with
  1. paired differences of held-out loss (mean ± paired SE over the same sequences);
  2. the C2 replicate rule: run-to-run SD ~ |C2 - C| / sqrt(2) per metric; an arm difference is
     called robust if it exceeds 3x that SD (2x SD for a four-run interaction). One pair gives an
     SD with one degree of freedom, so this is a crude screen;
  3. arm D's hypotheses: (1) D - A on English L2, (2) the interaction (D - A) - (C - B),
     (3) nats of English gained per nat of Italian lost, with a percentile bootstrap over sequences.

    python scripts/analyze_track_f.py --summary reports/track_f/results_final.json \
        --paired dev=reports/track_f/paired_loss_dev_final.json \
        --paired test=reports/track_f/paired_loss_test_final.json --out reports/track_f/analysis_final
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ARM_PAIRS = [("B", "A"), ("C", "B"), ("D", "A"), ("C", "D"), ("D", "B")]
COST_STEPS = [  # (label, from, to): English gained / Italian lost when moving from -> to
    ("replay at 1x LR (A -> B)", "A", "B"),
    ("replay at 0.25x LR (D -> C)", "D", "C"),
    ("lower LR without replay (A -> D)", "A", "D"),
    ("lower LR with replay (B -> C)", "B", "C"),
]


def se(x: np.ndarray) -> float:
    return float(x.std(ddof=1) / math.sqrt(len(x)))


def paired(per_seq: dict[str, list[float]]) -> dict:
    m = {k: np.asarray(v, dtype=np.float64) for k, v in per_seq.items()}
    out = {}
    for a, b in ARM_PAIRS + [("C2", "C")]:
        d = m[a] - m[b]
        out[f"{a} - {b}"] = {"mean": float(d.mean()), "paired_se": se(d)}
    for c in ("C", "C2"):
        d = (m["D"] - m["A"]) - (m[c] - m["B"])
        out[f"(D - A) - ({c} - B)"] = {"mean": float(d.mean()), "paired_se": se(d)}
    return out


def cost_ratios(it: dict, en: dict, draws: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for label, frm, to in COST_STEPS:
        gain = np.asarray(en[frm]) - np.asarray(en[to])      # English loss removed
        lost = np.asarray(it[to]) - np.asarray(it[frm])      # Italian loss added
        boot = [gain[rng.integers(0, len(gain), len(gain))].mean()
                / lost[rng.integers(0, len(lost), len(lost))].mean() for _ in range(draws)]
        out[label] = {"english_gained": float(gain.mean()), "italian_lost": float(lost.mean()),
                      "ratio": float(gain.mean() / lost.mean()),
                      "bootstrap95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    return out


# An SD estimated from one pair has one degree of freedom: its 95% upper bound is
# sd / sqrt(chi2_{0.025, 1}) = 31.9 x sd. Used as a worst-case sensitivity check.
SD_UPPER95_FACTOR = 31.910159349643973
LOSS_METRICS = ("italian_dev_ce", "italian_dev_bpb", "italian_test_ce", "italian_test_bpb", "english_l2_ce")


def replicate_rule(runs: dict) -> dict:
    """Run-to-run SD from C vs C2 per metric and every arm difference screened against it.
    For benchmarks the harness also gives a sampling stderr; the SE of a difference is taken as
    sqrt(sum of squared stderrs) (independent-samples approximation)."""
    out = {}
    for metric, c in runs["C"].items():
        c2 = runs["C2"].get(metric)
        if c2 is None or c["value"] is None or c2["value"] is None:
            continue
        sd = abs(c2["value"] - c["value"]) / math.sqrt(2)

        def se_of(*names):
            errs = [runs[n][metric].get("stderr") for n in names]
            return None if any(e is None for e in errs) else math.sqrt(sum(e * e for e in errs))

        diffs = {}
        terms = {f"{a} - {b}": ([a], [b]) for a, b in ARM_PAIRS}
        terms["(D - A) - (C - B)"] = (["D", "B"], ["A", "C"])
        for key, (plus, minus) in terms.items():
            if not all(metric in runs[n] for n in plus + minus):
                continue
            d = sum(runs[n][metric]["value"] for n in plus) - sum(runs[n][metric]["value"] for n in minus)
            k = 2 if len(plus) == 2 else 1      # interaction of four runs: SD x sqrt(4)
            se_d = se_of(*plus, *minus)
            diffs[key] = {"difference": d, "exceeds_3_run_sd": abs(d) > 3 * k * sd,
                          "exceeds_3_run_sd_upper95": abs(d) > 3 * k * sd * SD_UPPER95_FACTOR,
                          "sampling_se": se_d,
                          "exceeds_2_sampling_se": None if se_d is None else abs(d) > 2 * se_d}
        se_rep = se_of("C", "C2")
        out[metric] = {"C": c["value"], "C2": c2["value"], "run_sd": sd, "threshold_3sd": 3 * sd,
                       "run_sd_upper95": sd * SD_UPPER95_FACTOR,
                       "replicate_sampling_se": se_rep,
                       "replicate_z": None if not se_rep else abs(c2["value"] - c["value"]) / se_rep,
                       "differences": diffs}
    return out


def fmt(x: float) -> str:
    return f"{x:+.4f}"


def markdown(res: dict) -> str:
    lines = ["# Track F: pre-registered rules applied to the final evaluations", "",
             "Generated by `scripts/analyze_track_f.py`. Single runs per arm, plus one data-order "
             "replicate of C (C2). Paired SE = standard error over the same held-out sequences "
             "(evaluation-sample noise only).", ""]
    lines += ["## 1. Paired loss differences (nats/token, mean ± paired SE)", "",
              "| Difference | " + " | ".join(res["paired"]) + " |",
              "|---|" + "---:|" * len(res["paired"])]
    keys = list(next(iter(res["paired"].values())).keys())
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(
            f"{fmt(v[k]['mean'])} ± {v[k]['paired_se']:.4f}" for v in res["paired"].values()) + " |")
    lines += ["", "## 2. Replicate rule on held-out loss (pre-registered)", "",
              "Run-to-run SD ≈ |C2 − C| / √2; an arm difference is robust if it exceeds 3 SD "
              "(6 SD for the four-run interaction). One replicate pair gives an SD with one degree "
              "of freedom: a crude screen, not a confidence interval.", "",
              "| Metric | C | C2 | run SD | 3 SD | B−A | C−B | D−A | C−D | (D−A)−(C−B) |",
              "|---|---:|---:|---:|---:|---|---|---|---|---|"]
    cols = ("B - A", "C - B", "D - A", "C - D", "(D - A) - (C - B)")
    for metric, r in res["replicate_rule"].items():
        if metric not in LOSS_METRICS:
            continue
        cells = [f"{fmt(r['differences'][k]['difference'])} "
                 f"{'✓' if r['differences'][k]['exceeds_3_run_sd'] else '✗'}" for k in cols]
        lines.append(f"| {metric} | {r['C']:.4f} | {r['C2']:.4f} | {r['run_sd']:.4f} | "
                     f"{r['threshold_3sd']:.4f} | " + " | ".join(cells) + " |")
    lines += ["", "**Sensitivity: the same rule at the 95% upper bound of the run SD** (one degree of "
              "freedom: upper bound = 31.9 × the estimate). Differences that still pass are robust even "
              "if the single replicate pair happened to agree by luck.", "",
              "| Metric | run SD (95% upper) | 3 SD | B−A | C−B | D−A | C−D | (D−A)−(C−B) |",
              "|---|---:|---:|---|---|---|---|---|"]
    for metric, r in res["replicate_rule"].items():
        if metric not in LOSS_METRICS:
            continue
        cells = [f"{fmt(r['differences'][k]['difference'])} "
                 f"{'✓' if r['differences'][k]['exceeds_3_run_sd_upper95'] else '✗'}" for k in cols]
        lines.append(f"| {metric} | {r['run_sd_upper95']:.4f} | {3 * r['run_sd_upper95']:.4f} | "
                     + " | ".join(cells) + " |")
    lines += ["", "## 2b. Benchmarks (descriptive screen, not pre-registered)", "",
              "z = |C2 − C| / sampling SE of that difference: z well above 2 means run-to-run variation "
              "exceeds the benchmark's own sampling noise. For arm differences, ✓ = exceeds both 3 run SD "
              "and 2 sampling SE, ~ = exceeds only one, ✗ = neither; (✓)/(✗) = no sampling SE available, run-SD test only. A run SD near zero (C and C2 "
              "agree by chance) makes the first test meaningless, so read ✓/~ together with z.", "",
              "| Metric | C | C2 | z | B−A | C−B | D−A | C−D | (D−A)−(C−B) |",
              "|---|---:|---:|---:|---|---|---|---|---|"]
    for metric, r in res["replicate_rule"].items():
        if metric in LOSS_METRICS:
            continue
        cells = []
        for k in cols:
            d = r["differences"].get(k)
            if d is None:
                cells.append("–")
                continue
            if d["exceeds_2_sampling_se"] is None:   # no sampling stderr from the harness
                mark = "(✓)" if d["exceeds_3_run_sd"] else "(✗)"
            else:
                hits = [d["exceeds_3_run_sd"], d["exceeds_2_sampling_se"]]
                mark = "✓" if all(hits) else ("~" if any(hits) else "✗")
            cells.append(f"{fmt(d['difference'])} {mark}")
        z = "–" if r["replicate_z"] is None else f"{r['replicate_z']:.1f}"
        lines.append(f"| {metric} | {r['C']:.4f} | {r['C2']:.4f} | {z} | " + " | ".join(cells) + " |")
    lines += ["", "## 3. English gained per nat of Italian lost (percentile bootstrap 95% over sequences)", ""]
    for split, ratios in res["cost_ratios"].items():
        lines += [f"**{split}**", "", "| Step | EN gained | IT lost | ratio | 95% |", "|---|---:|---:|---:|---|"]
        for label, r in ratios.items():
            lines.append(f"| {label} | {r['english_gained']:.4f} | {r['italian_lost']:.4f} | "
                         f"{r['ratio']:.1f} | [{r['bootstrap95'][0]:.1f}, {r['bootstrap95'][1]:.1f}] |")
        lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--paired", action="append", required=True, metavar="SPLIT=PATH")
    p.add_argument("--bootstrap", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True, help="Output prefix (.json and .md are added)")
    args = p.parse_args()

    runs = json.loads(args.summary.read_text())["runs"]
    res = {"inputs": {"summary": str(args.summary)}, "paired": {}, "cost_ratios": {}}
    for item in args.paired:
        split, path = item.split("=", 1)
        data = json.loads(Path(path).read_text())
        res["inputs"][f"paired_{split}"] = path
        ps = data["per_sequence"]
        it_key = next(k for k in ps if k.startswith("italian"))
        res["paired"][f"{it_key}"] = paired(ps[it_key])
        res["paired"].setdefault("english_l2", paired(ps["english_l2"]))
        res["cost_ratios"][f"{it_key} with english_l2"] = cost_ratios(
            ps[it_key], ps["english_l2"], args.bootstrap, args.seed)
    res["replicate_rule"] = replicate_rule(runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(res, indent=2) + "\n")
    args.out.with_suffix(".md").write_text(markdown(res) + "\n")
    print(f"wrote {args.out.with_suffix('.md')} and .json")


if __name__ == "__main__":
    main()
