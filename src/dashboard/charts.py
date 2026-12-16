"""Plotly chart builders. Every function returns a figure; the app only calls st.plotly_chart."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.dashboard import theme as T

FONT = dict(family="IBM Plex Sans, system-ui, sans-serif", color=T.INK, size=12)


def _base(fig: go.Figure, title: str | None = None, height: int = 340, legend: bool = False) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=14)) if title else None,
        height=height, margin=dict(l=8, r=8, t=44 if title else 12, b=8),
        paper_bgcolor=T.SURFACE, plot_bgcolor=T.SURFACE, font=FONT, showlegend=legend,
        legend=dict(orientation="h", y=-0.18, x=0), hoverlabel=dict(bgcolor="#fff", font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor=T.AXIS, ticks="outside", tickcolor=T.AXIS, tickfont=dict(color=T.INK_2))
    fig.update_yaxes(gridcolor=T.GRID, zeroline=False, tickfont=dict(color=T.INK_2))
    return fig


def revenue_trend(monthly: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=monthly["month"], y=monthly["net_revenue"], mode="lines+markers",
        line=dict(color=T.PRIMARY, width=2), marker=dict(size=7, line=dict(color="#fff", width=2)),
        hovertemplate="%{x|%b %Y}<br>Net revenue: %{y:,.0f}<extra></extra>",
    ))
    fig.update_yaxes(tickformat=".2s", rangemode="tozero")
    return _base(fig, "Net revenue by month")


def bar_by_category(df: pd.DataFrame, value: str, title: str, fmt: str = ".2s", horizontal: bool = True,
                    x_min: float | None = None, x_max: float | None = None) -> go.Figure:
    d = df.sort_values(value, ascending=True)
    colors = [T.CATEGORY_COLORS.get(c, T.PRIMARY) for c in d["category"]]
    if horizontal:
        fig = go.Figure(go.Bar(x=d[value], y=d["category"], orientation="h", marker=dict(color=colors, cornerradius=4),
                               text=d[value], texttemplate="%{text:" + fmt + "}", textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{x:" + fmt + "}<extra></extra>"))
        upper = x_max if x_max is not None else max(float(d[value].max()), 0) * 1.18  # headroom for the value labels
        lower = x_min if x_min is not None else min(0.0, float(d[value].min()) * 1.18)
        fig.update_xaxes(showgrid=True, gridcolor=T.GRID, tickformat=fmt, range=[lower, upper])
        fig.update_yaxes(showgrid=False)
    else:
        fig = go.Figure(go.Bar(x=d["category"], y=d[value], marker=dict(color=colors, cornerradius=4)))
    return _base(fig, title, height=300)


def bar_by_store(df: pd.DataFrame, value: str, title: str, fmt: str = ".2s") -> go.Figure:
    d = df.sort_values("store_id")
    fig = go.Figure(go.Bar(x=d["store_id"], y=d[value], marker=dict(color=T.PRIMARY, cornerradius=4),
                           text=d[value], texttemplate="%{text:" + fmt + "}", textposition="outside", cliponaxis=False,
                           hovertemplate="%{x}: %{y:" + fmt + "}<extra></extra>"))
    fig.update_yaxes(tickformat=fmt, range=[0, float(d[value].max()) * 1.15])
    return _base(fig, title, height=300)


def demand_vs_sales(monthly: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=monthly["month"], y=monthly["demand"], name="Demand (what customers wanted)",
                             line=dict(color=T.SERIES_2, width=2), mode="lines+markers", marker=dict(size=6, line=dict(color="#fff", width=2))))
    fig.add_trace(go.Scatter(x=monthly["month"], y=monthly["units_sold"], name="Units sold",
                             line=dict(color=T.PRIMARY, width=2), mode="lines+markers", marker=dict(size=6, line=dict(color="#fff", width=2))))
    fig.update_yaxes(tickformat=".2s", rangemode="tozero")
    return _base(fig, "Demand vs units sold by month", legend=True)


def rate_trend(monthly: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=monthly["month"], y=monthly["stockout_rate"], name="Stockout days",
                             line=dict(color="#dc3c3d", width=2), mode="lines+markers", marker=dict(size=6, line=dict(color="#fff", width=2))))
    fig.add_trace(go.Scatter(x=monthly["month"], y=monthly["overstock_rate"], name="Heavy overstock days",
                             line=dict(color="#1757ac", width=2), mode="lines+markers", marker=dict(size=6, line=dict(color="#fff", width=2))))
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    return _base(fig, "Share of store-product-days by month", legend=True)


def heatmap(df: pd.DataFrame, index: str, columns: str, value: str, title: str, fmt: str = ".0%") -> go.Figure:
    p = df.pivot(index=index, columns=columns, values=value)
    labels = p.apply(lambda col: col.map(lambda v: "" if pd.isna(v) else format(v, fmt)))  # blank where there is no data
    fig = go.Figure(go.Heatmap(
        z=p.values, x=list(p.columns), y=list(p.index), colorscale=[[0, "#cce3fd"], [1, "#0e3d7e"]], hoverongaps=False,
        text=labels.values, texttemplate="%{text}", hovertemplate="%{y} / %{x}: %{z:" + fmt + "}<extra></extra>",
        colorbar=dict(tickformat=fmt, thickness=10),
    ))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return _base(fig, title, height=320)


def discount_chart(table: pd.DataFrame) -> go.Figure:
    """One axis per chart (no dual axis): units on the left, net revenue per row on the right panel."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Avg units sold per store-product-day", "Avg net revenue per store-product-day"),
                        horizontal_spacing=0.12)
    x = [f"{int(v)}%" for v in table["discount"]]
    fig.add_trace(go.Bar(x=x, y=table["avg_units"], marker=dict(color=T.PRIMARY, cornerradius=4),
                         hovertemplate="Discount %{x}<br>%{y:,.1f} units<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Bar(x=x, y=table["avg_net_revenue"], marker=dict(color=T.SERIES_2, cornerradius=4),
                         hovertemplate="Discount %{x}<br>%{y:,.0f}<extra></extra>"), row=1, col=2)
    fig.update_xaxes(title_text="Discount level", row=1, col=1)
    fig.update_xaxes(title_text="Discount level", row=1, col=2)
    fig.update_yaxes(rangemode="tozero")
    fig.update_annotations(font=dict(size=12, color=T.INK_2))
    fig = _base(fig, None, height=350)
    fig.update_layout(margin=dict(l=8, r=8, t=40, b=8))
    return fig


def simple_bar(df: pd.DataFrame, x: str, y: str, title: str, fmt: str = ".1f", color: str = T.PRIMARY, y_title: str | None = None) -> go.Figure:
    fig = go.Figure(go.Bar(x=df[x].astype(str), y=df[y], marker=dict(color=color, cornerradius=4),
                           text=df[y], texttemplate="%{text:" + fmt + "}", textposition="outside", cliponaxis=False,
                           hovertemplate="%{x}: %{y:" + fmt + "}<extra></extra>"))
    fig.update_yaxes(range=[0, float(df[y].max()) * 1.15], title_text=y_title)
    fig = _base(fig, title, height=300)
    if y_title:
        fig.update_layout(margin=dict(l=52, r=8, t=44, b=8))
    return fig


def risk_bar(inv: pd.DataFrame) -> go.Figure:
    order = ["stockout risk", "reorder now", "ok", "overstock risk"]
    counts = inv["risk"].value_counts().reindex(order, fill_value=0)
    fig = go.Figure(go.Bar(
        x=counts.index, y=counts.values, marker=dict(color=[T.RISK_COLORS[r] for r in counts.index], cornerradius=4),
        text=counts.values, textposition="outside", cliponaxis=False,
        hovertemplate="%{x}: %{y} store-products<extra></extra>",
    ))
    fig.update_yaxes(range=[0, float(counts.max()) * 1.15 + 1], title_text="Store-products")
    fig = _base(fig, "Where inventory stands today", height=300)
    fig.update_layout(margin=dict(l=52, r=8, t=44, b=8))
    return fig


def forecast_vs_actual(g: pd.DataFrame, title: str) -> go.Figure:
    g = g.sort_values("date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["date"], y=g["demand"], name="Actual demand", line=dict(color=T.INK_2, width=2)))
    fig.add_trace(go.Scatter(x=g["date"], y=g["forecast"], name="Forecast (blend)", line=dict(color=T.PRIMARY, width=2)))
    fig.update_yaxes(rangemode="tozero", title_text="Units per day")
    return _base(fig, title, height=340, legend=True)


def model_comparison(metrics: pd.DataFrame, metric: str = "MAE") -> go.Figure:
    d = metrics.sort_values(metric, ascending=True)
    colors = [T.PRIMARY if m.startswith("blend") else T.MUTED for m in d["model"]]
    fig = go.Figure(go.Bar(x=d[metric], y=d["model"], orientation="h", marker=dict(color=colors, cornerradius=4),
                           text=d[metric], texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=True, gridcolor=T.GRID, title_text=f"{metric} (lower is better)", range=[0, float(d[metric].max()) * 1.15])
    return _base(fig, f"Test-set error by model ({metric})", height=340)


def cost_curve(grid: pd.DataFrame, category: str, lead_time: int) -> go.Figure:
    g = grid[(grid["category"] == category) & (grid["lead_time"] == lead_time)].sort_values("service_level")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["service_level"], y=g["total_cost"], name="Total cost", line=dict(color=T.PRIMARY, width=2),
                             mode="lines+markers", marker=dict(size=7, line=dict(color="#fff", width=2))))
    best = g.loc[g["total_cost"].idxmin()]
    fig.add_trace(go.Scatter(x=[best["service_level"]], y=[best["total_cost"]], name="Lowest cost", mode="markers",
                             marker=dict(size=12, color=T.SERIES_2, line=dict(color="#fff", width=2))))
    fig.update_xaxes(tickformat=".1%", title_text="Service level")
    fig.update_yaxes(tickformat=".2s", title_text="Holding + shortage cost")
    return _base(fig, f"{category}: cost vs service level ({lead_time}-day lead time)", legend=True)


def profit_gain_bar(promo: pd.DataFrame, top: int = 15) -> go.Figure:
    d = promo[promo["action"] == "change"].nlargest(top, "profit_gain_pct").sort_values("profit_gain_pct")
    labels = d["store_id"] + " / " + d["product_id"]
    fig = go.Figure(go.Bar(x=d["profit_gain_pct"], y=labels, orientation="h", marker=dict(color=T.PRIMARY, cornerradius=4),
                           text=d["profit_gain_pct"], texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: +%{x:.1f}% expected profit<extra></extra>"))
    fig.update_xaxes(title_text="Expected profit gain (%)", showgrid=True, gridcolor=T.GRID)
    fig.update_yaxes(showgrid=False)
    return _base(fig, f"Top {len(d)} promotion changes by expected profit gain", height=420)
