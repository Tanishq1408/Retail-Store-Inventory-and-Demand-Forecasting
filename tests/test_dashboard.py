"""Tests for the dashboard layer: KPI definitions, filters, recommendation rules and the upload path.

The KPI reference values were verified by hand against `data/processed/sales_data_processed.csv`
(and match the Power BI guide). The recommendation tests re-derive the rules independently of
`reorder_table` / `recommend_promotions`.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.app_api import load_default_data, run_recommendations
from src.config import REPORTS_DIR
from src.dashboard import kpis as K
from src.data.ingestion import REQUIRED_COLUMNS, validate_upload
from src.models.model_evaluation import wape


@pytest.fixture(scope="module")
def df():
    return load_default_data()


@pytest.fixture(scope="module")
def rec(df):
    return run_recommendations(df, lead_time_days=3)


# ------------------------------------------------------------------ KPIs
def test_headline_kpis_match_verified_values(df):
    k = K.summary_kpis(df)
    assert k["net_revenue"] == pytest.approx(412_590_589.82, rel=1e-6)
    assert k["units_sold"] == 6_750_876
    assert k["total_demand"] == 7_928_104
    assert k["fill_rate"] == pytest.approx(0.8249, abs=1e-4)
    assert k["unmet_units"] == 1_388_383
    assert k["stockout_rate"] == pytest.approx(0.1368, abs=1e-4)
    assert k["overstock_rate"] == pytest.approx(0.2141, abs=1e-4)
    assert k["excess_inventory_share"] == pytest.approx(0.3955, abs=1e-4)
    assert k["days_of_cover"] == pytest.approx(3.389, abs=1e-3)
    assert k["avg_discount_pct"] == pytest.approx(0.0938, abs=1e-4)
    assert k["promo_lift"] == pytest.approx(0.2598, abs=1e-3)
    assert k["epidemic_impact"] == pytest.approx(-0.3648, abs=1e-3)


def test_kpis_are_additive_across_groups(df):
    """Revenue and units of the parts must add up to the whole (no double counting)."""
    by_cat = K.kpis_by(df, "category")
    by_store = K.kpis_by(df, "store_id")
    whole = K.summary_kpis(df)
    for part in (by_cat, by_store):
        assert part["net_revenue"].sum() == pytest.approx(whole["net_revenue"])
        assert part["units_sold"].sum() == whole["units_sold"]
        assert part["total_demand"].sum() == whole["total_demand"]
    assert K.monthly_trend(df)["net_revenue"].sum() == pytest.approx(whole["net_revenue"])


def test_fill_rate_is_bounded_and_unmet_is_non_negative(df):
    d = K.enrich(df)
    assert (d["unmet_units"] >= 0).all()
    assert (d["fulfilled_units"] <= d["demand"]).all()
    assert 0 < K.summary_kpis(df)["fill_rate"] <= 1


def test_filters(df):
    sub = K.apply_filters(df, "2023-01-01", "2023-03-31", ["Toys"], ["S001", "S002"])
    assert sub["date"].between("2023-01-01", "2023-03-31").all()
    assert set(sub["category"]) == {"Toys"} and set(sub["store_id"]) <= {"S001", "S002"}
    assert len(K.apply_filters(df, categories=[], stores=[])) == len(df)  # empty = no filter
    assert K.apply_filters(df, "2030-01-01", "2030-02-01").empty
    assert K.summary_kpis(K.apply_filters(df, "2030-01-01", "2030-02-01")) == {}


def test_previous_period_and_delta(df):
    # a full year has a previous year only when the data covers it
    assert K.previous_period(df, "2022-01-01", "2022-12-31") is None
    prev = K.previous_period(df, "2023-01-01", "2023-12-31")
    assert prev == (pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31"))
    d = K.kpi_delta(df, "2023-01-01", "2023-12-31", "net_revenue")
    y22 = K.summary_kpis(K.apply_filters(df, "2022-01-01", "2022-12-31"))["net_revenue"]
    y23 = K.summary_kpis(K.apply_filters(df, "2023-01-01", "2023-12-31"))["net_revenue"]
    assert d == pytest.approx(y23 / y22 - 1) and d == pytest.approx(-0.0253, abs=1e-3)
    assert K.kpi_delta(df, "2022-01-01", "2022-12-31", "net_revenue") is None


def test_discount_and_price_tables(df):
    t = K.discount_table(df)
    assert list(t["discount"]) == [0, 5, 10, 15, 20, 25] and t["rows"].sum() == len(df)
    assert K.price_position_table(df)["rows"].sum() == len(df)


# ------------------------------------------------------------------ inventory rules
def test_inventory_rules_rederived(rec):
    inv = rec["inventory"]
    assert len(inv) == 100
    pos = inv["inventory_level"] + inv["in_transit"]
    # the risk flag follows the documented inequalities
    stockout = pos < inv["expected_lt_demand"] - 0.011
    reorder = (pos >= inv["expected_lt_demand"] + 0.011) & (pos < inv["order_up_to"] - 0.011)
    assert (inv.loc[stockout, "risk"] == "stockout risk").all()
    assert (inv.loc[reorder, "risk"] == "reorder now").all()
    ok = inv["risk"] == "ok"
    assert ((pos[ok] >= inv.loc[ok, "order_up_to"] - 0.011)).all()
    assert (inv.loc[ok, "days_of_cover"] <= inv.loc[ok, "overstock_days"] + 1e-9).all()
    # safety stock = z * sigma and order-up-to = expected demand + safety stock
    z = norm.ppf(inv["service_level"])
    assert (inv["order_up_to"] - inv["expected_lt_demand"]).to_numpy() == pytest.approx((z * inv["sigma_lt"]).to_numpy(), abs=0.05)  # columns are rounded to 2 decimals
    # order quantity never negative; zero for overstock and ok
    assert (inv["suggested_order_qty"] >= 0).all()
    assert (inv.loc[inv["risk"] == "overstock risk", "suggested_order_qty"] == 0).all()
    assert (inv.loc[ok, "suggested_order_qty"] == 0).all()
    needs = inv["risk"].isin(["stockout risk", "reorder now"])
    assert (inv.loc[needs, "suggested_order_qty"] > 0).all()
    # ordering up to the target covers the target
    qty = inv.loc[needs, "suggested_order_qty"] + pos[needs]
    assert (qty >= inv.loc[needs, "order_up_to"] - 0.011).all()


def test_in_transit_matches_raw_orders(df, rec):
    inv = rec["inventory"].set_index(["store_id", "product_id"])
    last = df["date"].max()
    lead_time = 3  # orders placed in the last (lead_time - 1) days before today have not arrived yet
    recent = df[(df["date"] >= last - pd.Timedelta(days=lead_time - 1)) & (df["date"] < last)]
    expected = recent.groupby(["store_id", "product_id"])["units_ordered"].sum()
    assert inv["in_transit"].reindex(expected.index).to_numpy() == pytest.approx(expected.to_numpy())


def test_longer_lead_time_needs_more_stock(df, rec):
    rec7 = run_recommendations(df, lead_time_days=7)
    assert rec7["inventory"]["expected_lt_demand"].sum() > rec["inventory"]["expected_lt_demand"].sum()
    assert rec7["inventory"]["suggested_order_qty"].sum() >= rec["inventory"]["suggested_order_qty"].sum()


def test_service_level_override(df):
    hi = run_recommendations(df, 3, service_level=0.999)["inventory"]
    lo = run_recommendations(df, 3, service_level=0.80)["inventory"]
    assert (hi["safety_stock"] >= lo["safety_stock"]).all()
    assert hi["suggested_order_qty"].sum() >= lo["suggested_order_qty"].sum()


# ------------------------------------------------------------------ promotion rules
def test_promotion_rules(rec):
    p = rec["promotions"]
    assert len(p) == 100
    assert (p["best_profit"] >= p["current_profit"] - 0.011).all()      # never recommends something worse
    change = p["action"] == "change"
    assert (p.loc[change, "profit_gain_pct"] > 2.0).all()               # 2% minimum-gain rule
    assert (p.loc[~change, "profit_gain_pct"] == 0).all()
    assert (p.loc[~change, "best_discount"] == p.loc[~change, "current_discount"]).all()
    assert set(p["best_discount"]) <= {0, 5, 10, 15, 20, 25} and set(p["best_promotion"]) <= {0, 1}
    assert (p["inventory_limited"] == (p["best_demand"] > p["inventory_level"])).all()


def test_every_recommendation_has_an_explanation(rec):
    assert rec["inventory"]["explanation"].str.len().gt(20).all()
    assert rec["promotions"]["explanation"].str.len().gt(20).all()


# ------------------------------------------------------------------ forecast reports
def test_reported_accuracy_reproduces_from_forecast_file():
    """The WAPE in model_metrics.csv must equal the WAPE recomputed from the raw test forecasts."""
    fc = pd.read_csv(REPORTS_DIR / "test_forecasts.csv")
    metrics = pd.read_csv(REPORTS_DIR / "model_metrics.csv")
    reported = metrics[(metrics["split"] == "test") & metrics["model"].str.startswith("blend")]["WAPE_%"].iloc[0]
    assert wape(fc["demand"], fc["forecast"]) == pytest.approx(reported, abs=0.05)
    assert fc["forecast"].ge(0).all() and fc["date"].min() >= "2023-10-01"  # test window only


# ------------------------------------------------------------------ uploads
def _upload_frame(df):
    sub = df[df["date"] >= "2023-10-01"].copy()
    sub["date"] = sub["date"].dt.strftime("%Y-%m-%d")
    return sub.rename(columns={"store_id": "Store ID", "weather_condition": "Weather Condition"})


def test_upload_accepts_loose_column_names(df):
    out, errors = validate_upload(_upload_frame(df))
    assert out is not None and set(REQUIRED_COLUMNS) <= set(out.columns)


def test_upload_rejects_missing_columns(df):
    out, errors = validate_upload(_upload_frame(df).drop(columns=["demand"]))
    assert out is None and "demand" in errors[0]


def test_upload_rejects_too_little_history(df):
    short = df[df["date"] >= "2024-01-20"].copy()
    out, errors = validate_upload(short)
    assert out is None and any("at least" in e for e in errors)


def test_recommendations_work_on_upload_with_unseen_store(df):
    """A store the model has never seen must not crash the app (falls back to a simple forecast)."""
    sub = df[df["date"] >= "2023-10-01"].copy()
    new = sub[sub["store_id"] == "S001"].copy()
    new["store_id"] = "S999"
    out, _ = validate_upload(pd.concat([sub, new]).assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d")))
    result = run_recommendations(out, 3)
    inv = result["inventory"]
    assert len(inv) == 120 and inv["forecast"].notna().all() and inv["suggested_order_qty"].ge(0).all()
