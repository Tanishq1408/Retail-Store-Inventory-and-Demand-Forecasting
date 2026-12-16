"""Visual theme: palette, page CSS and small HTML components."""
from __future__ import annotations

import streamlit as st

# Chart ink and surfaces (validated reference palette, light mode)
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
PAGE = "#f4f5f7"

# Categorical slots in fixed order. A category always keeps its colour, whatever the filters.
CATEGORY_COLORS = {
    "Groceries": "#257de0",
    "Furniture": "#f47230",
    "Clothing": "#00b894",
    "Electronics": "#f2a600",
    "Toys": "#ee7fac",
}
PRIMARY = "#257de0"
MUTED = "#84b9f3"
SERIES_2 = "#f47230"

# Status colours (reserved; always paired with a text label)
RISK_COLORS = {
    "stockout risk": "#dc3c3d",
    "reorder now": "#f18a59",
    "overstock risk": "#1757ac",
    "ok": "#0aac23",
}
GOOD_TEXT = "#006c10"
BAD_TEXT = "#b42324"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame {{ font-family: 'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
.stApp {{ background: {PAGE}; }}
.block-container {{ padding-top: 2.2rem; max-width: 1280px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; color: {INK}; }}
section[data-testid="stSidebar"] {{ background: #ffffff; border-right: 1px solid {GRID}; }}
.kpi {{ background: {SURFACE}; border: 1px solid rgba(11,11,11,0.10); border-radius: 8px; padding: 14px 16px 12px; min-height: 112px; height: 100%; }}
.kpi .label {{ color: {INK_2}; font-size: 0.82rem; margin-bottom: 2px; }}
.kpi .value {{ color: {INK}; font-size: 1.75rem; font-weight: 600; line-height: 1.2; }}
.kpi .sub {{ color: {INK_2}; font-size: 0.78rem; margin-top: 4px; }}
.kpi .up {{ color: {GOOD_TEXT}; font-weight: 500; }}
.kpi .down {{ color: {BAD_TEXT}; font-weight: 500; }}
.note {{ background: #eef4fd; border-left: 3px solid {PRIMARY}; padding: 10px 14px; border-radius: 4px; color: {INK}; font-size: 0.9rem; }}
.warn {{ background: #fff6e0; border-left: 3px solid #f2a600; padding: 10px 14px; border-radius: 4px; color: {INK}; font-size: 0.9rem; }}
.pill {{ display:inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.75rem; font-weight: 500; color: #fff; }}
div[data-testid="stTabs"] button {{ font-weight: 500; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = "", delta: float | None = None, good_when_up: bool = True) -> str:
    """HTML for one KPI card. `delta` is a relative change (0.05 = +5%) vs the previous period."""
    delta_html = ""
    if delta is not None and delta == delta:
        up = delta >= 0
        good = up == good_when_up
        arrow = "▲" if up else "▼"
        cls = "up" if good else "down"
        delta_html = f'<span class="{cls}">{arrow} {abs(delta):.1%}</span> vs previous period'
    sub_html = f'<div class="sub">{delta_html or sub}</div>' if (delta_html or sub) else ""
    return f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>{sub_html}</div>'


def kpi_row(cards: list[str]) -> None:
    cols = st.columns(len(cards))
    for col, html in zip(cols, cards):
        col.markdown(html, unsafe_allow_html=True)


def note(text: str, kind: str = "note") -> None:
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def fmt_money(x: float) -> str:
    if x != x:
        return "n/a"
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(x) >= div:
            return f"{x / div:,.1f}{suf}"
    return f"{x:,.0f}"


def fmt_int(x: float) -> str:
    return "n/a" if x != x else f"{x:,.0f}"


def fmt_pct(x: float, digits: int = 1) -> str:
    return "n/a" if x != x else f"{x:.{digits}%}"
