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

from paper_figure_style import apply_journal_style, save_figure_variants, soften_axes

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLISHED_SNAPSHOT_CSV = (
    REPO_ROOT / "results" / "published_vestnik_kazatk_2026" / "table_6_safety_policy_outcomes.csv"
)

SEQUENCE_COLOR = "#7a7a7a"
STATIC_COLOR = "#9a9a9a"
FINAL_COLOR = "#1f1f1f"
ORACLE_COLOR = "#4e4e4e"
EDGE_COLOR = "#202020"
LABEL_BOX = {"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.92}


def _pick_float(row: dict[str, Any], keys: tuple[str, ...], source: Path) -> float:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return float(row[key])
    raise ValueError(f"Row missing any of {keys} in {source}: {row}")


def load_policy_outcomes(path: Path) -> list[dict[str, Any]]:
    """Load policy coverage and expected-harm rows from a CSV or JSON artifact."""
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Policy outcomes artifact not found: {resolved}")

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
        raise ValueError(f"No policy rows found in {resolved}")

    parsed: list[dict[str, Any]] = []
    for row in rows:
        name = str(
            row.get("policy_line")
            or row.get("policy_variant")
            or row.get("policy")
            or row.get("decision")
            or row.get("name")
            or ""
        ).strip()
        if not name:
            raise ValueError(f"Row missing policy_line/policy_variant/policy column in {resolved}: {row}")
        role = str(row.get("role") or "").strip().lower()
        if not role:
            lower = name.lower()
            if "static" in lower:
                role = "static"
            elif "oracle" in lower:
                role = "oracle"
            elif "harm" in lower:
                role = "final"
            else:
                role = "sequence"
        parsed.append(
            {
                "name": name,
                "coverage": _pick_float(row, ("coverage", "coverage_realized"), resolved),
                "expected_harm": _pick_float(row, ("expected_harm", "mean_expected_harm"), resolved),
                "role": role,
            }
        )
    return parsed


def draw_sequence(ax: plt.Axes, rows: list[dict[str, Any]]) -> None:
    non_static = [r for r in rows if r["role"] != "static"]
    oracle_rows = [r for r in non_static if r["role"] == "oracle"]
    deployable = [r for r in non_static if r["role"] != "oracle"]

    if len(deployable) >= 2:
        ax.plot(
            [r["coverage"] for r in deployable],
            [r["expected_harm"] for r in deployable],
            color=SEQUENCE_COLOR,
            linewidth=1.0,
            zorder=1,
        )
    if deployable and oracle_rows:
        ax.plot(
            [deployable[-1]["coverage"], oracle_rows[0]["coverage"]],
            [deployable[-1]["expected_harm"], oracle_rows[0]["expected_harm"]],
            color=ORACLE_COLOR,
            linewidth=1.0,
            linestyle=(0, (3, 2)),
            zorder=1,
        )


def draw_points(ax: plt.Axes, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        cov = row["coverage"]
        harm = row["expected_harm"]
        role = row["role"]
        if role == "final":
            ax.scatter(cov, harm, s=54, color=FINAL_COLOR, edgecolor=EDGE_COLOR, linewidth=0.9, zorder=3)
        elif role == "oracle":
            ax.scatter(cov, harm, s=44, color="white", edgecolor=ORACLE_COLOR, linewidth=1.0, marker="D", zorder=3)
        elif role == "static":
            ax.scatter(cov, harm, s=44, color="white", edgecolor=STATIC_COLOR, linewidth=1.1, marker="s", zorder=3)
        elif "legacy" in row["name"].lower():
            ax.scatter(cov, harm, s=42, color="#b0b0b0", edgecolor=EDGE_COLOR, linewidth=0.7, marker="^", zorder=3)
        else:
            ax.scatter(cov, harm, s=40, color="#8a8a8a", edgecolor=EDGE_COLOR, linewidth=0.7, zorder=3)


def add_labels(ax: plt.Axes, rows: list[dict[str, Any]], x_span: float, y_span: float) -> None:
    mid_x = 0.5 * (min(r["coverage"] for r in rows) + max(r["coverage"] for r in rows))
    for row in rows:
        cov = row["coverage"]
        harm = row["expected_harm"]
        is_right_side = cov >= mid_x and row["role"] != "oracle"
        dx = -0.028 * x_span if is_right_side else 0.028 * x_span
        dy = 0.035 * y_span if row["role"] != "oracle" else -0.015 * y_span
        ha = "right" if is_right_side else "left"
        ax.text(
            cov + dx,
            harm + dy,
            row["name"],
            fontsize=8.3,
            ha=ha,
            va="center",
            bbox=LABEL_BOX,
        )


def build_figure(
    rows: list[dict[str, Any]],
    *,
    add_title: bool = True,
) -> tuple[plt.Figure, plt.Text | None]:
    covs = [r["coverage"] for r in rows]
    harms = [r["expected_harm"] for r in rows]
    x_span = max(max(covs) - min(covs), 0.05)
    y_span = max(max(harms) - min(harms), 0.01)

    fig, ax = plt.subplots(figsize=(6.35, 4.45), constrained_layout=False)
    draw_sequence(ax, rows)
    draw_points(ax, rows)
    add_labels(ax, rows, x_span=x_span, y_span=y_span)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Expected harm")
    ax.set_xlim(min(covs) - 0.12 * x_span, max(covs) + 0.16 * x_span)
    ax.set_ylim(min(harms) - 0.14 * y_span, max(harms) + 0.16 * y_span)
    soften_axes(ax, grid_axis="both")

    title_artist = None
    if add_title:
        title_artist = fig.suptitle(
            "Harm–coverage behavior of static, legacy selective, and final decision-aware policies",
            fontsize=9.8,
            y=0.965,
        )
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.14, top=0.86 if add_title else 0.92)
    return fig, title_artist


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Figure 5 (policy harm-coverage) from pipeline CSV/JSON artifacts."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to policy-outcomes CSV/JSON produced by a pipeline run.",
    )
    parser.add_argument(
        "--published-snapshot",
        action="store_true",
        help="Read the archived Vestnik KazATK 2026 published table snapshot instead of a local run output.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/paper_figures/policy_harm_coverage"),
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
            "Provide --input <path-to-policy-outcomes.csv|json> from an experiment run, "
            "or pass --published-snapshot to render from results/published_vestnik_kazatk_2026/."
        )

    rows = load_policy_outcomes(source_path)
    apply_journal_style()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / "policy_harm_coverage"

    fig, title_artist = build_figure(rows, add_title=True)
    save_figure_variants(fig, base, title_artist=title_artist)
    plt.close(fig)


if __name__ == "__main__":
    main()
