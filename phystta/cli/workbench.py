"""Render the portable workbench around a saved experiment JSON."""

from __future__ import annotations

from base64 import b64encode
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FONTS = (
    ("Inter", "inter-400-500", "Inter-OFL.txt"),
    ("JetBrains Mono", "jetbrains-mono-400-500", "JetBrainsMono-OFL.txt"),
)


def workbench_template() -> str:
    """Inline the presentation and font assets for a network-free HTML file."""
    fonts = ROOT / "workbench_fonts"
    rules = []
    for family, name, _ in FONTS:
        data = b64encode((fonts / f"{name}.woff2").read_bytes()).decode("ascii")
        rules.append(
            f'@font-face{{font-family:"{family}";font-style:normal;font-weight:400 500;'
            f'font-display:swap;src:url(data:font/woff2;base64,{data}) format("woff2");}}'
        )
    licenses = "\n\n".join((fonts / license_name).read_text(encoding="utf-8") for _, _, license_name in FONTS)
    html = (ROOT / "explorer.html").read_text(encoding="utf-8")
    for key, name in (("STYLE", "workbench.css"), ("CHARTS", "workbench_charts.js"), ("UI", "workbench_ui.js")):
        html = html.replace(f"__WORKBENCH_{key}__", (ROOT / name).read_text(encoding="utf-8"))
    return html.replace("__WORKBENCH_FONTS__", "\n".join(rules)).replace("__FONT_LICENSES__", licenses)


def render_workbench(experiment_json: str, *, template: str | None = None) -> str:
    """Embed an existing artifact without changing its values or schema."""
    source = workbench_template() if template is None else template
    return source.replace("__EXPERIMENT__", experiment_json.replace("<", r"\u003c"))
