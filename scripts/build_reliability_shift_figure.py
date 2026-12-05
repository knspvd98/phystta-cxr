#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper_figure_style import add_panel_label, apply_journal_style, save_figure_variants, soften_axes

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLISHED_SNAPSHOT_CSV = (
    REPO_ROOT / "results" / "published_vestnik_kazatk_2026" / "table_3_technical_shift_robustness.csv"
)

LINE_COLOR = "#3f3f3f"
MARKER_FACE = "white"
GROUP_SHADE = "#f7f7f7"
SEPARATOR_COLOR = "#cdcdcd"
GROUP_TEXT = "#767676"


def _format_shift_label(label: str) -> str:
    replacements = {
        "Heel-like": "Heel-\nlike",
        "Scatter-like": "Scatter-\nlike",
        "Exposure + Poisson": "Exposure+\nPoisson",
        "Motion blur": "Motion\nblur",
        "Mixed stress": "Mixed\nstress",
    }
    return replacements.get(label, label)


def _pick_float(row: dict[str, Any], keys: tuple[str, ...], source: Path) -> float:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return float(row[key])
    raise ValueError(f"Row missing any of {keys} in {source}: {row}")


def load_shift_series(path: Path) -> tuple[list[str], list[float], list[float]]:
    """Load shift-family AUROC and expected-harm series from a CSV or JSON artifact."""
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Shift metrics artifact not found: {resolved}")

    rows: list[dict[str, Any]]
    if resolved.suffix.lower() == ".json":
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            rows = payload
        elif isinstance(payload, dict) and isinstance(payload.get("rows"), list):
            rows = payload["rows"]
        else:
            raise ValueError(f"Unsupported JSON schema in {resolved}; expected list or {{'rows': [...]}}.")
    else:
        with resolved.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"No shift rows found in {resolved}")

    labels: list[str] = []
    auroc: list[float] = []
    expected_harm: list[float] = []
    for row in rows:
        label = str(
            row.get("shift_family") or row.get("shift_type") or row.get("shift") or row.get("name") or ""
        ).strip()
        if not label:
            raise ValueError(f"Row missing shift_family/shift_type/shift column in {resolved}: {row}")
        labels.append(_format_shift_label(label))
        auroc.append(_pick_float(row, ("auroc", "auroc_macro", "macro_auroc"), resolved))
        expected_harm.append(_pick_float(row, ("expected_harm", "mean_expected_harm"), resolved))
    return labels, auroc, expected_harm


def _padded_limits(values: list[float], pad_frac: float = 0.12) -> tuple[float, float]:
    lo = min(values)
    hi = max(values)
    span = max(hi - lo, 0.01)
    return (lo - span * pad_frac, hi + span * (pad_frac * 1.4))


def add_group_structure(ax: plt.Axes, y_top: float, n_items: int) -> None:
    if n_items < 4:
        return
    ax.axvspan(-0.45, 2.45, color=GROUP_SHADE, zorder=0)
    ax.axvline(2.5, color=SEPARATOR_COLOR, linewidth=0.75, linestyle=(0, (2, 2)), zorder=1)
    ax.text(
        1.0,
        y_top,
        "Principal technical shifts",
        ha="center",
        va="bottom",
        fontsize=7.1,
        color=GROUP_TEXT,
    )
    ax.text(
        min(n_items - 1.0, 2.5 + (n_items - 3.0) / 2.0),
        y_top,
        "Supportive stress families",
        ha="center",
        va="bottom",
        fontsize=7.1,
        color=GROUP_TEXT,
    )


def draw_panel(
    ax: plt.Axes,
    shift_families: list[str],
    values: list[float],
    ylabel: str,
    panel_label: str,
    ylim: tuple[float, float],
) -> None:
    x = list(range(len(shift_families)))
    ax.plot(
        x,
        values,
        color=LINE_COLOR,
        linewidth=1.35,
        marker="o",
        markersize=4.1,
        markerfacecolor=MARKER_FACE,
        markeredgecolor=LINE_COLOR,
        markeredgewidth=0.9,
        zorder=3,
    )
    ax.set_xlim(-0.35, len(shift_families) - 0.65)
    ax.set_ylim(*ylim)
    ax.set_xticks(x)
    ax.set_xticklabels(shift_families)
    ax.set_ylabel(ylabel)
    soften_axes(ax, grid_axis="y")
    add_panel_label(ax, panel_label)
    margin = (ylim[1] - ylim[0]) * 0.035
    add_group_structure(ax, ylim[1] - margin, len(shift_families))


def build_figure(
    shift_families: list[str],
    auroc: list[float],
    expected_harm: list[float],
    *,
    add_title: bool = True,
) -> tuple[plt.Figure, plt.Text | None]:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.45), constrained_layout=False)
    draw_panel(
        axes[0],
        shift_families,
        auroc,
        ylabel="AUROC",
        panel_label="A",
        ylim=_padded_limits(auroc),
    )
    draw_panel(
        axes[1],
        shift_families,
        expected_harm,
        ylabel="Expected harm",
        panel_label="B",
        ylim=_padded_limits(expected_harm),
    )
    title_artist = None
    if add_title:
        title_artist = fig.suptitle(
            "Degradation of reliability metrics across the principal technical shift families",
            fontsize=9.8,
            y=0.965,
        )
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.205, top=0.84 if add_title else 0.90, wspace=0.18)
    return fig, title_artist


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Figure 3 (reliability degradation across technical shifts) from pipeline CSV/JSON artifacts."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to shift-metrics CSV/JSON produced by a pipeline run.",
    )
    parser.add_argument(
        "--published-snapshot",
        action="store_true",
        help="Read the archived Vestnik KazATK 2026 published table snapshot instead of a local run output.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/paper_figures/reliability_shift_degradation"),
        help="Directory for output figure variants.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input is not None:
        source_path = args.input
    elif args.published_snapshot:
        source_path = PUBLISHED_SNAPSHOT_CSV
    else:
        raise SystemExit(
            "Provide --input <path-to-shift-metrics.csv|json> from an experiment run, "
            "or pass --published-snapshot to render from results/published_vestnik_kazatk_2026/."
        )

    shift_families, auroc, expected_harm = load_shift_series(source_path)
    apply_journal_style()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / "reliability_shift_degradation"

    fig, title_artist = build_figure(shift_families, auroc, expected_harm, add_title=True)
    save_figure_variants(fig, base, title_artist=title_artist)
    plt.close(fig)


if __name__ == "__main__":
    main()
