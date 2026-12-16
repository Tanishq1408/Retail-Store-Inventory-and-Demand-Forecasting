"""KPI definitions for the dashboard (pure pandas, no Streamlit).

These are the same definitions as the Power BI guide, so both tools show the same numbers.

Dataset has no revenue column, so:
    net revenue = units_sold * price * (1 - discount / 100)

Historical (backward-looking) inventory KPIs use the day's own demand:
    stockout day = inventory_level < demand
    overstock day = inventory_level >= OVERSTOCK_MULTIPLE * demand
They are NOT the same thing as the model's forward-looking risk flags in
`src.recommendations.inventory_recommendations`, which look at the lead time ahead.
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd

OVERSTOCK_MULTIPLE = 5  # stock >= 5x the day's demand counts as heavy overstock


def apply_filters(
    df: pd.DataFrame,
    start=None,
    end=None,
    categories: Iterable[str] | None = None,
    stores: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Filter by inclusive date range, categories and stores (None / empty = no filter)."""
    out = df
    if start is not None:
        out = out[out["date"] >= pd.Timestamp(start)]
    if end is not None:
        out = out[out["date"] <= pd.Timestamp(end)]
    if categories:
        out = out[out["category"].isin(list(categories))]
    if stores:
        out = out[out["store_id"].isin(list(stores))]
    return out


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Add row-level helper columns used by every KPI."""
    d = df.copy()
    d["gross_revenue"] = d["units_sold"] * d["price"]
    d["net_revenue"] = d["gross_revenue"] * (1 - d["discount"] / 100)
    d["fulfilled_units"] = np.minimum(d["units_sold"], d["demand"])
    d["unmet_units"] = (d["demand"] - d["units_sold"]).clip(lower=0)
    d["revenue_gap"] = d["unmet_units"] * d["price"] * (1 - d["discount"] / 100)
    d["stockout_day"] = (d["inventory_level"] < d["demand"]).astype(int)
    d["overstock_day"] = (d["inventory_level"] >= OVERSTOCK_MULTIPLE * d["demand"]).astype(int)
    d["overstock_units"] = d["inventory_level"] * d["overstock_day"]
    return d


def _div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def summary_kpis(df: pd.DataFrame) -> dict:
    """All headline KPIs for a (filtered) frame. Accepts raw or enriched frames."""
    d = df if "net_revenue" in df.columns else enrich(df)
    if d.empty:
        return {}
    net, gross = d["net_revenue"].sum(), d["gross_revenue"].sum()
    sold, demand = d["units_sold"].sum(), d["demand"].sum()
    n_stores = d["store_id"].nunique()
    promo, nopromo = d.loc[d["promotion"] == 1, "units_sold"], d.loc[d["promotion"] == 0, "units_sold"]
    epi, nonepi = d.loc[d["epidemic"] == 1, "units_sold"], d.loc[d["epidemic"] == 0, "units_sold"]
    return {
        "net_revenue": net,
        "units_sold": sold,
        "avg_selling_price": _div(net, sold),
        "revenue_per_store": _div(net, n_stores),
        "total_demand": demand,
        "fill_rate": _div(d["fulfilled_units"].sum(), demand),
        "unmet_units": d["unmet_units"].sum(),
        "revenue_gap": d["revenue_gap"].sum(),
        "revenue_gap_pct": _div(d["revenue_gap"].sum(), net),
        "stockout_rate": d["stockout_day"].mean(),
        "overstock_rate": d["overstock_day"].mean(),
        "excess_inventory_share": _div(d["overstock_units"].sum(), d["inventory_level"].sum()),
        "days_of_cover": _div(d["inventory_level"].sum(), sold),
        "replenishment_ratio": _div(d["units_ordered"].sum(), sold),
        "avg_discount_pct": 1 - _div(net, gross),
        "discount_cost": gross - net,
        "promo_lift": _div(promo.mean(), nopromo.mean()) - 1 if len(promo) and len(nopromo) else float("nan"),
        "epidemic_impact": _div(epi.mean(), nonepi.mean()) - 1 if len(epi) and len(nonepi) else float("nan"),
    }


def previous_period(df_full: pd.DataFrame, start, end) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """The equally long window right before [start, end]; None if it is not fully inside the data."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    n = (end - start).days + 1
    prev_end = start - pd.Timedelta(days=1)
    prev_start = prev_end - pd.Timedelta(days=n - 1)
    if prev_start < df_full["date"].min():
        return None
    return prev_start, prev_end


def kpi_delta(
    df_full: pd.DataFrame, start, end, metric: str, categories=None, stores=None
) -> float | None:
    """Relative change of `metric` versus the previous equally long period (None if unavailable)."""
    prev = previous_period(df_full, start, end)
    if prev is None:
        return None
    cur = summary_kpis(apply_filters(df_full, start, end, categories, stores))
    old = summary_kpis(apply_filters(df_full, prev[0], prev[1], categories, stores))
    if not cur or not old or not old.get(metric) or np.isnan(old[metric]):
        return None
    return cur[metric] / old[metric] - 1


# ---------------------------------------------------------------- tables for charts

def _group_kpis(d: pd.DataFrame, by: str | list[str], fn: Callable[[pd.DataFrame], dict]) -> pd.DataFrame:
    rows = []
    for key, g in d.groupby(by, observed=True):
        rows.append({**(dict(zip(by, key)) if isinstance(by, list) else {by: key}), **fn(g)})
    return pd.DataFrame(rows)


def kpis_by(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Summary KPIs per group (category, store_id, ...)."""
    d = enrich(df)
    return _group_kpis(d, by, summary_kpis)


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    d = enrich(df)
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    t = d.groupby("month").agg(
        net_revenue=("net_revenue", "sum"), units_sold=("units_sold", "sum"), demand=("demand", "sum"),
        stockout_rate=("stockout_day", "mean"), overstock_rate=("overstock_day", "mean"),
        days=("date", "nunique"),
    ).reset_index()
    t["fill_rate"] = (d.groupby("month")["fulfilled_units"].sum() / d.groupby("month")["demand"].sum()).to_numpy()
    return t


def discount_table(df: pd.DataFrame) -> pd.DataFrame:
    """Average units and net revenue per store-product-day at each discount level."""
    d = enrich(df)
    return (
        d.groupby("discount")
        .agg(avg_units=("units_sold", "mean"), avg_net_revenue=("net_revenue", "mean"), rows=("units_sold", "size"))
        .reset_index()
    )


def price_position_table(df: pd.DataFrame) -> pd.DataFrame:
    """Average demand by our price relative to the competitor's."""
    d = df.copy()
    gap = d["price"] / d["competitor_pricing"] - 1
    d["price_position"] = pd.cut(
        gap, [-np.inf, -0.10, -0.03, 0.03, 0.10, np.inf],
        labels=["> 10% cheaper", "3-10% cheaper", "Similar (±3%)", "3-10% pricier", "> 10% pricier"],
    )
    return d.groupby("price_position", observed=True).agg(avg_units=("units_sold", "mean"), rows=("units_sold", "size")).reset_index()


def driver_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Average units sold per store-product-day by an external driver (season, weather, epidemic...)."""
    return df.groupby(col, observed=True).agg(avg_units=("units_sold", "mean"), rows=("units_sold", "size")).reset_index()
