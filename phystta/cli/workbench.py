"""Render the portable workbench around a saved experiment JSON."""

from __future__ import annotations

from base64 import b64encode
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FONTS = (
    ("IBM Plex Mono", "normal", "400", "plex-mono-400"),
    ("IBM Plex Mono", "normal", "500", "plex-mono-500"),
    ("IBM Plex Sans", "normal", "400", "plex-sans-400"),
    ("IBM Plex Sans", "normal", "500", "plex-sans-500"),
    ("Newsreader", "normal", "400 500", "newsreader-400-500"),
    ("Newsreader", "italic", "400", "newsreader-italic-400"),
)


def workbench_template() -> str:
    """Inline the presentation and font assets for a network-free HTML file."""
    fonts = ROOT / "workbench_fonts"
    rules = []
    for family, style, weight, name in FONTS:
        data = b64encode((fonts / f"{name}.woff2").read_bytes()).decode("ascii")
        rules.append(
            f'@font-face{{font-family:"{family}";font-style:{style};font-weight:{weight};'
            f'font-display:swap;src:url(data:font/woff2;base64,{data}) format("woff2");}}'
        )
    licenses = "\n\n".join(
        (fonts / name).read_text(encoding="utf-8") for name in ("Plex-OFL.txt", "Newsreader-OFL.txt")
    )
    html = (ROOT / "explorer.html").read_text(encoding="utf-8")
    for key, name in (("STYLE", "workbench.css"), ("CHARTS", "workbench_charts.js"), ("UI", "workbench_ui.js")):
        html = html.replace(f"__WORKBENCH_{key}__", (ROOT / name).read_text(encoding="utf-8"))
    return html.replace("__WORKBENCH_FONTS__", "\n".join(rules)).replace("__FONT_LICENSES__", licenses)


def render_workbench(experiment_json: str, *, template: str | None = None) -> str:
    """Embed an existing artifact without changing its values or schema."""
    source = workbench_template() if template is None else template
    return source.replace("__EXPERIMENT__", experiment_json.replace("<", r"\u003c"))
