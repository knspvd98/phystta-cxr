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
    REPO_ROOT / "results" / "published_vestnik_kazatk_2026" / "table_4_intervention_progression.csv"
)

STEM_COLOR = "#c8c8c8"
LINE_COLOR = "#9a9a9a"
BASE_FACE = "#9b9b9b"
SELECTED_FACE = "#222222"
TOKEN_FACE = "white"
EDGE_COLOR = "#2f2f2f"


def _wrap_label(name: str) -> str:
    replacements = {
        "Linear subspace variant": "Linear subspace\nvariant",
        "Matrix projection variant": "Matrix projection\nvariant",
        "Steering variant": "Steering\nvariant",
        "Hard task-preserving head-subspace": "Hard task-preserving\nhead-subspace",
        "Soft task-preserving recovery mainline": "Soft task-preserving\nrecovery mainline",
        "Token-aware extension": "Token-aware\nextension",
    }
    return replacements.get(name, name)


def _pick_float(row: dict[str, Any], keys: tuple[str, ...], source: Path) -> float:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return float(row[key])
    raise ValueError(f"Row missing any of {keys} in {source}: {row}")


def load_intervention_series(path: Path) -> tuple[list[str], list[float], list[float], list[str]]:
    """Load intervention progression metrics from a CSV or JSON artifact."""
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Intervention metrics artifact not found: {resolved}")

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
        raise ValueError(f"No intervention rows found in {resolved}")

    labels: list[str] = []
    expected_harm: list[float] = []
    ece: list[float] = []
    roles: list[str] = []
    for row in rows:
        name = str(
            row.get("intervention_family")
            or row.get("intervention")
            or row.get("eraser_variant")
            or row.get("method")
            or row.get("name")
            or ""
        ).strip()
        if not name:
            raise ValueError(f"Row missing intervention_family/method column in {resolved}: {row}")
        labels.append(_wrap_label(name))
        expected_harm.append(_pick_float(row, ("expected_harm", "mean_expected_harm"), resolved))
        ece.append(_pick_float(row, ("ece", "macro_ece", "ece_macro"), resolved))
        roles.append(str(row.get("role") or "ablation").strip().lower())
    return labels, expected_harm, ece, roles


def _padded_limits(values: list[float], pad_frac: float = 0.12) -> tuple[float, float]:
    lo = min(values)
    hi = max(values)
    span = max(hi - lo, 0.005)
    return (lo - span * pad_frac, hi + span * pad_frac)


def draw_lollipop_panel(
    ax: plt.Axes,
    interventions: list[str],
    values: list[float],
    roles: list[str],
    xlabel: str,
    panel_label: str,
    xlim: tuple[float, float],
    *,
    show_labels: bool,
) -> None:
    y = list(range(len(interventions)))
    baseline = xlim[0]

    ax.plot(values, y, color=LINE_COLOR, linewidth=0.75, zorder=2)
    ax.hlines(y, baseline, values, colors=STEM_COLOR, linewidth=1.0, zorder=1)

    for idx, (yi, xi) in enumerate(zip(y, values)):
        role = roles[idx] if idx < len(roles) else "ablation"
        if role == "selected_mainline":
            ax.scatter(
                xi,
                yi,
                s=46,
                color=SELECTED_FACE,
                edgecolor=EDGE_COLOR,
                linewidth=0.8,
                zorder=4,
            )
        elif role == "token_extension":
            ax.scatter(
                xi,
                yi,
                s=42,
                color=TOKEN_FACE,
                edgecolor=EDGE_COLOR,
                linewidth=1.0,
                marker="D",
                zorder=4,
            )
        else:
            ax.scatter(
                xi,
                yi,
                s=34,
                color=BASE_FACE,
                edgecolor=EDGE_COLOR,
                linewidth=0.7,
                zorder=3,
            )

    ax.set_yticks(y)
    if show_labels:
        ax.set_yticklabels(interventions)
        ax.tick_params(axis="y", pad=4)
        for label in ax.get_yticklabels():
            label.set_linespacing(0.95)
            label.set_va("center")
    else:
        ax.tick_params(axis="y", labelleft=False, length=0)
    ax.set_xlabel(xlabel)
    ax.set_xlim(*xlim)
    ax.invert_yaxis()
    soften_axes(ax, grid_axis="x")
    add_panel_label(ax, panel_label)


def build_figure(
    interventions: list[str],
    expected_harm: list[float],
    ece: list[float],
    roles: list[str] | None = None,
    *,
    add_title: bool = True,
) -> tuple[plt.Figure, plt.Text | None]:
    resolved_roles = roles or ["ablation"] * len(interventions)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9), constrained_layout=False, sharey=True)

    draw_lollipop_panel(
        axes[0],
        interventions,
        expected_harm,
        resolved_roles,
        xlabel="Expected harm",
        panel_label="A",
        xlim=_padded_limits(expected_harm),
        show_labels=True,
    )
    draw_lollipop_panel(
        axes[1],
        interventions,
        ece,
        resolved_roles,
        xlabel="ECE",
        panel_label="B",
        xlim=_padded_limits(ece),
        show_labels=False,
    )

    title_artist = None
    if add_title:
        title_artist = fig.suptitle(
            "Intervention benefit across the representation-repair progression",
            fontsize=9.8,
            y=0.965,
        )
    fig.subplots_adjust(left=0.28, right=0.995, bottom=0.13, top=0.84 if add_title else 0.91, wspace=0.10)
    return fig, title_artist


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Figure 4 (intervention progression) from pipeline CSV/JSON artifacts."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to intervention-metrics CSV/JSON produced by a pipeline run.",
    )
    parser.add_argument(
        "--published-snapshot",
        action="store_true",
        help="Read the archived Vestnik KazATK 2026 published table snapshot instead of a local run output.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/paper_figures/intervention_progression"),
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
            "Provide --input <path-to-intervention-metrics.csv|json> from an experiment run, "
            "or pass --published-snapshot to render from results/published_vestnik_kazatk_2026/."
        )

    interventions, expected_harm, ece, roles = load_intervention_series(source_path)
    apply_journal_style()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / "intervention_progression"

    fig, title_artist = build_figure(interventions, expected_harm, ece, roles, add_title=True)
    save_figure_variants(fig, base, title_artist=title_artist)
    plt.close(fig)


if __name__ == "__main__":
    main()
