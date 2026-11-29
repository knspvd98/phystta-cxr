"""Generate aggregate tables and vector figures from a completed benchmark."""

from __future__ import annotations

import csv

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

COLORS = ("#182e3c", "#087d79", "#c75f38", "#8b7c39", "#735da5", "#577b90")


def write_report(out, experiment):
    results = experiment["rows"]
    dataset = experiment["dataset"]
    methods = experiment["methods"]
    columns = ["shift", "level", "method", "rows", "positives", "clusters", "ece",
               "task_accuracy", "clean_shift_delta_brier", "distortion_rms", "linear_auc", "rbf_auc"]
    for metric in results[0]["metrics"]:
        columns.extend([metric, f"{metric}_ci_low", f"{metric}_ci_high", f"{metric}_valid_resamples"])
    with (out / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        table = csv.DictWriter(handle, columns)
        table.writeheader()
        for result in results:
            row = {name: result.get(name) for name in columns}
            row.update(result["support"])
            if result["nuisance"]:
                row.update({f"{kind}_auc": value for kind, value in result["nuisance"].items()})
            for metric, stats in result["metrics"].items():
                row[metric] = stats["value"]
                row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = stats["ci95"]
                row[f"{metric}_valid_resamples"] = stats["valid_resamples"]
            table.writerow({key: None if isinstance(val, float) and not np.isfinite(val) else val
                            for key, val in row.items()})

    artifacts = ["metrics.csv"]
    lines = [f"# {dataset['name']} · {experiment['id']}", "", dataset["evidence"], "",
             f"Test cohort: {experiment['cohorts']['test']['rows']} observations. "
             f"Intervals use paired {dataset['unit']} resampling.", "",
             f"Source: {experiment['config']['source_model']['name']}. "
             "Development data fit the interventions and select source regularization.", "",
             "| Shift at maximum severity | Method | AUROC | Brier | Δ Brier vs shifted source (95% interval) |",
             "| --- | --- | ---: | ---: | ---: |"]
    for family, shift in experiment["shifts"].items():
        fig = Figure(figsize=(10.2, 4.8), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 2)
        for (method, name), color in zip(methods.items(), COLORS):
            method_rows = [r for r in results if r["shift"] == family and r["method"] == method]
            x = [r["level"] for r in method_rows]
            for ax, metric in zip(axes, ("auroc", "brier")):
                vals = [r["metrics"][metric]["value"] for r in method_rows]
                intervals = np.array([r["metrics"][metric]["ci95"] for r in method_rows], dtype=float)
                ax.plot(x, vals, "o-", ms=3, lw=1.4, label=name, color=color)
                if method in ("source", "projection"):
                    ax.fill_between(x, *intervals.T, color=color, alpha=.12, linewidth=0)
                ax.set(xlabel="Transform intensity", ylabel=metric.upper() if metric == "auroc" else "Brier score",
                       xticks=x)
                ax.grid(axis="y", alpha=.22)
                ax.spines[["top", "right"]].set_visible(False)
            final = method_rows[-1]["metrics"]
            delta = final["delta_brier"]
            lo, hi = delta["ci95"]
            interval = f"{lo:+.3f}, {hi:+.3f}" if lo is not None and hi is not None else "undefined"
            lines.append(f"| {shift['name']} | {name} | {final['auroc']['value']:.3f} | "
                         f"{final['brier']['value']:.3f} | {delta['value']:+.3f} ({interval}) |")
        fig.suptitle(f"{dataset['name']} · {shift['name']}", ha="left", x=.035)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
        name = f"{family}.pdf"
        fig.savefig(out / name, format="pdf", metadata={"Title": f"{dataset['name']} — {shift['name']}",
                              "CreationDate": None, "ModDate": None})
        artifacts.append(name)
    lines.extend(["", "Shaded bands show pointwise 95% intervals for the frozen source and soft projection.",
                  "Comparisons are exploratory and have no multiplicity correction.", "", "## Scope", ""])
    lines.extend(f"- {item}" for item in dataset["limitations"])
    lines.extend(["- The shifts are controlled image-space transformations.",
                  "- Probe AUROC measures decodability under the fitted probe family.",
                  "- View sensitivity is the dispersion under five fixed views.", "",
                  "See experiment.json for nuisance probes, distortion, calibration and selective prediction.", ""])
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return [*artifacts, "report.md"]
