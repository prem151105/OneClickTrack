"""Score benchmark results: summary table (Markdown + JSON) and success / precision plots.

    python -m oneclicktrack.eval.report --root /path/to/OTB100 --results results/otb --out results/otb_report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .datasets import load_otb
from .metrics import IOU_THRESHOLDS, PIXEL_THRESHOLDS, sequence_scores, summarize

LABELS = {
    "full": "OneClickTrack (full)",
    "base": "Base region matcher",
    "no-kalman": "w/o Kalman motion",
    "no-distractor": "w/o distractor memory",
    "no-border": "w/o border-aware score",
    "no-memory": "w/o keyframe memory",
    "no-prior": "w/o motion prior",
    "cluster-box": "patch-cluster box output",
    "fixed-size": "w/o adaptive resolution",
    "csrt": "OpenCV CSRT",
    "kcf": "OpenCV KCF",
    "mil": "OpenCV MIL",
}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--results", nargs="+", required=True, help="one or more result folders from run_benchmark")
    p.add_argument("--out", default="results/report")
    args = p.parse_args(argv)

    seqs = {s.name: s for s in load_otb(args.root, verbose=False)}
    methods = {}
    for rdir in args.results:
        for d in sorted(Path(rdir).iterdir()):
            if d.is_dir():
                methods[d.name] = d
    # only sequences every method finished -> a fair comparison
    common = set(seqs)
    for d in methods.values():
        common &= {f.stem for f in d.glob("*.txt")}
    common = sorted(common)
    if not common:
        raise SystemExit("no sequence was completed by every method")

    rows, per_method_seq = {}, {}
    for m, d in methods.items():
        per = {}
        fps_frames, fps_secs = 0, 0.0
        for name in common:
            pred = np.loadtxt(d / f"{name}.txt", delimiter=",").reshape(-1, 4)
            per[name] = sequence_scores(pred, seqs[name].gt)
            meta = json.loads((d / f"{name}.json").read_text())
            fps_frames += meta["frames"]
            fps_secs += meta["seconds"]
        s = summarize(list(per.values()))
        s["FPS"] = fps_frames / max(fps_secs, 1e-9)
        rows[m] = s
        per_method_seq[m] = {k: {"AUC": float(v["success"].mean()), "P20": float(v["precision"][20])} for k, v in per.items()}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    order = sorted(rows, key=lambda m: -rows[m]["AUC"])
    lines = [f"Sequences: {len(common)} (OTB one-pass evaluation, frame 0 = initialisation)", "",
             "| Method | AUC (%) | Precision@20px (%) | Norm. Prec.@0.2 (%) | Success@0.5 (%) | FPS |",
             "|---|---|---|---|---|---|"]
    for m in order:
        r = rows[m]
        lines.append(f"| {LABELS.get(m, m)} | {100 * r['AUC']:.1f} | {100 * r['Precision@20px']:.1f} | "
                     f"{100 * r['NormPrecision@0.2']:.1f} | {100 * r['Success@0.5']:.1f} | {r['FPS']:.1f} |")
    table = "\n".join(lines)
    (out / "summary.md").write_text(table + "\n")
    (out / "summary.json").write_text(json.dumps({"sequences": common, "methods": rows,
                                                  "per_sequence": per_method_seq}, indent=1))
    print(table)
    _plots(rows, order, out)


def _plots(rows, order, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for m in order:
        r = rows[m]
        style = "-" if m in ("full",) else ("--" if m in ("csrt", "kcf", "mil") else ":")
        lw = 2.6 if m == "full" else 1.5
        axes[0].plot(IOU_THRESHOLDS, r["success_curve"], style, lw=lw,
                     label=f"{LABELS.get(m, m)} [{100 * r['AUC']:.1f}]")
        axes[1].plot(PIXEL_THRESHOLDS, r["precision_curve"], style, lw=lw,
                     label=f"{LABELS.get(m, m)} [{100 * r['Precision@20px']:.1f}]")
    axes[0].set(title="Success plot (OPE)", xlabel="Overlap threshold", ylabel="Success rate", xlim=(0, 1), ylim=(0, 1))
    axes[1].set(title="Precision plot (OPE)", xlabel="Location error threshold (px)", ylabel="Precision",
                xlim=(0, 50), ylim=(0, 1))
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="lower left" if ax is axes[0] else "lower right")
    fig.tight_layout()
    fig.savefig(out / "otb_success_precision.png", dpi=160)
    print(f"[report] -> {out}")


if __name__ == "__main__":
    main()
