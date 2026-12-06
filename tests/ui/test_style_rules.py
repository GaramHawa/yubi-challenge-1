"""Automated UI style-rule enforcement against Section 7.3 banned list (INV-20)."""

from __future__ import annotations

import re
from pathlib import Path

_WEB_DIR = Path(__file__).resolve().parents[2] / "src" / "bondengine" / "web"
_CSS_PATH = _WEB_DIR / "static" / "style.css"
_JS_PATH = _WEB_DIR / "static" / "app.js"
_TEMPLATES_DIR = _WEB_DIR / "templates"


def test_css_and_js_line_limits_and_tokens() -> None:
    css_lines = _CSS_PATH.read_text(encoding="utf-8").splitlines()
    js_lines = _JS_PATH.read_text(encoding="utf-8").splitlines()
    assert len(css_lines) <= 250, f"style.css has {len(css_lines)} lines (max 250)"
    assert len(js_lines) <= 150, f"app.js has {len(js_lines)} lines (max 150)"

    css_text = "\n".join(css_lines)
    for token in ("#FFFFFF", "#111111", "#555555", "#B0B0B0", "#EFEFEF", "#0B3D91", "#A00000"):
        assert token.lower() in css_text.lower(), f"Required token {token} missing in style.css"


def test_inv_20_banned_list_across_css_and_templates() -> None:
    """INV-20: Fail on any gradient, shadow, non-zero radius, animation, remote URL, or banned pattern."""
    files = [_CSS_PATH, *_TEMPLATES_DIR.glob("*.html")]
    banned_patterns = [
        (r"gradient\s*\(", "CSS gradient"),
        (r"box-shadow\s*:", "box-shadow"),
        (r"text-shadow\s*:", "text-shadow"),
        (r"transition\s*:", "CSS transition"),
        (r"animation\s*:", "CSS animation"),
        (r"@keyframes", "@keyframes"),
        (r"@font-face", "@font-face"),
        (r"@import", "@import"),
        (r"https?://", "remote HTTP/HTTPS URL"),
        (r"\b(?:Inter|Poppins|Space\s+Grotesk)\b", "banned web font"),
        (r"lorem\s+ipsum", "lorem ipsum placeholder"),
        (r"AI-powered|ai-powered", "AI-powered marketing copy"),
        (r"dark-mode|darkmode", "dark-mode toggle"),
        (r"skeleton|shimmer|carousel|toast|modal", "banned UI widget"),
    ]
    for path in files:
        content = path.read_text(encoding="utf-8")
        # Check non-zero border-radius
        for match in re.finditer(r"border-radius\s*:\s*([^;\}]+)", content, re.IGNORECASE):
            val = match.group(1).strip()
            assert val in ("0", "0px"), f"Non-zero border-radius '{val}' in {path.name}"

        for pat, desc in banned_patterns:
            assert not re.search(pat, content, re.IGNORECASE), f"Banned {desc} found in {path.name}"

        # No non-ASCII emoji characters in CSS or templates
        for ch in content:
            assert ord(ch) < 0x1F300, f"Emoji character {ch!r} found in {path.name}"
