"""Retail Decision Desk: Streamlit dashboard for the Retail Store Inventory & Demand Forecasting project.

Run:  streamlit run app.py

All analytics live in `src/` (KPI definitions: src/dashboard/kpis.py, forecasting and
recommendations: src/app_api.py). This file only wires inputs to those functions and lays out the pages.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.business_assumptions import DEFAULT_LEAD_TIME_DAYS
from src.dashboard import charts as C
from src.dashboard import data_access as D
from src.dashboard import kpis as K
from src.dashboard import theme as T
from src.data.ingestion import REQUIRED_COLUMNS
from src.models.model_evaluation import mae, mape, rmse, wape
from src.pricing.price_analysis import price_elasticity, promotion_uplift
from src.recommendations.inventory_recommendations import settings_for

st.set_page_config(page_title="Retail Decision Desk", page_icon=":shopping_trolley:", layout="wide", initial_sidebar_state="expanded")
T.inject_css()

RISK_ORDER = {"stockout risk": 0, "reorder now": 1, "overstock risk": 2, "ok": 3}


# ======================================================================= sidebar
def sidebar() -> dict:
    st.sidebar.markdown("### Retail Decision Desk")
    st.sidebar.caption("Demand forecasts, pricing and inventory decisions for category managers.")

    source = st.sidebar.radio("Data source", ["Built-in dataset", "Upload my CSV"], help="The built-in dataset is the synthetic Kaggle retail data.")
    df, messages, is_default = None, [], True
    if source == "Upload my CSV":
        is_default = False
        file = st.sidebar.file_uploader("Sales CSV", type="csv", help="Same 16 columns as the built-in data. See the Data tab for a template.")
        if file is None:
            st.sidebar.info("Upload a CSV to continue, or switch back to the built-in dataset.")
            return {"df": None, "messages": [], "is_default": False}
        df, messages = D.parse_upload(file.getvalue())
    else:
        df = D.default_data()

    if df is None:
        return {"df": None, "messages": messages, "is_default": is_default}

    dmin, dmax = df["date"].min().date(), df["date"].max().date()
    st.sidebar.markdown("---")
    preset = st.sidebar.selectbox("Period", ["Full period", "Last 365 days", "Last 90 days", "Custom range"])
    if preset == "Full period":
        start, end = dmin, dmax
    elif preset == "Last 365 days":
        start, end = max(dmin, (pd.Timestamp(dmax) - pd.Timedelta(days=364)).date()), dmax
    elif preset == "Last 90 days":
        start, end = max(dmin, (pd.Timestamp(dmax) - pd.Timedelta(days=89)).date()), dmax
    else:
        picked = st.sidebar.date_input("From / to", value=(dmin, dmax), min_value=dmin, max_value=dmax)
        if isinstance(picked, tuple) and len(picked) == 2:
            start, end = picked
        else:
            st.sidebar.info("Pick an end date.")
            start, end = dmin, dmax

    cats_all = sorted(df["category"].dropna().unique())
    stores_all = sorted(df["store_id"].dropna().unique())
    cats = st.sidebar.multiselect("Categories", cats_all, default=cats_all)
    stores = st.sidebar.multiselect("Stores", stores_all, default=stores_all)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Inventory settings**")
    lead_time = st.sidebar.number_input("Supplier lead time (days)", 1, 14, DEFAULT_LEAD_TIME_DAYS, help="Days between placing an order and receiving it. The data suggests about 3.")
    override = st.sidebar.checkbox("Override recommended settings", value=False, help="By default each category uses the service level and overstock limit chosen by the backtest.")
    service_level, overstock_days = None, None
    if override:
        service_level = st.sidebar.slider("Service level", 0.80, 0.999, 0.95, 0.005, format="%.3f", help="Probability of not running out during the lead time.")
        overstock_days = st.sidebar.slider("Overstock limit (days of cover)", 2, 30, 7)

    return {
        "df": df, "messages": messages, "is_default": is_default, "start": pd.Timestamp(start), "end": pd.Timestamp(end),
        "cats": cats, "stores": stores, "lead_time": int(lead_time), "service_level": service_level, "overstock_days": overstock_days,
    }


# ======================================================================= pages
def page_overview(ctx: dict, view: pd.DataFrame) -> None:
    k = K.summary_kpis(view)
    d = lambda m: K.kpi_delta(ctx["df"], ctx["start"], ctx["end"], m, ctx["cats"], ctx["stores"])
    T.kpi_row([
        T.kpi_card("Net revenue", T.fmt_money(k["net_revenue"]), delta=d("net_revenue")),
        T.kpi_card("Units sold", T.fmt_money(k["units_sold"]), delta=d("units_sold")),
        T.kpi_card("Average selling price", f"{k['avg_selling_price']:,.2f}", "Revenue per unit sold", delta=d("avg_selling_price")),
        T.kpi_card("Revenue per store", T.fmt_money(k["revenue_per_store"]), f"{view['store_id'].nunique()} store(s) in view"),
        T.kpi_card("Fill rate", T.fmt_pct(k["fill_rate"]), "Share of demand actually sold"),
    ])
    st.write("")
    monthly = K.monthly_trend(view)
    by_cat = K.kpis_by(view, "category")
    by_store = K.kpis_by(view, "store_id")
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(C.revenue_trend(monthly), width="stretch")
    c2.plotly_chart(C.bar_by_category(by_cat, "net_revenue", "Net revenue by category"), width="stretch")
    c3, c4 = st.columns(2)
    c3.plotly_chart(C.bar_by_store(by_store, "net_revenue", "Net revenue by store"), width="stretch")
    top = by_cat.sort_values("net_revenue", ascending=False).iloc[0]
    share = top["net_revenue"] / by_cat["net_revenue"].sum()
    with c4:
        st.markdown("##### What stands out")
        st.markdown(
            f"- **{top['category']}** brings in the most revenue ({share:.0%} of the total).\n"
            f"- Customers wanted **{k['total_demand']:,.0f}** units and we sold **{k['units_sold']:,.0f}**, a fill rate of **{k['fill_rate']:.1%}**.\n"
            f"- On **{k['stockout_rate']:.0%}** of store-product-days stock was below that day's demand, "
            f"while **{k['overstock_rate']:.0%}** of days held at least {K.OVERSTOCK_MULTIPLE}x the demand.\n"
            f"- Discounts gave away **{T.fmt_money(k['discount_cost'])}** ({k['avg_discount_pct']:.1%} of list-price sales)."
        )
    T.note("Net revenue = units sold x price x (1 - discount). The dataset has no revenue column, so this is calculated. Changes compare with the previous period of the same length, when the data covers it.")


def page_demand(ctx: dict, view: pd.DataFrame) -> None:
    k = K.summary_kpis(view)
    T.kpi_row([
        T.kpi_card("Total demand", T.fmt_money(k["total_demand"]), "Units customers wanted"),
        T.kpi_card("Fill rate", T.fmt_pct(k["fill_rate"]), "Demand that became sales"),
        T.kpi_card("Unmet demand", T.fmt_money(k["unmet_units"]), "Units not sold"),
        T.kpi_card("Revenue opportunity", T.fmt_money(k["revenue_gap"]), f"{k['revenue_gap_pct']:.0%} of net revenue"),
    ])
    st.write("")
    T.note("Revenue opportunity is an upper estimate, not proven lost sales: much of the unmet demand happened on days when stock was sufficient.", "warn")
    st.write("")
    monthly = K.monthly_trend(view)
    by_cat = K.kpis_by(view, "category")
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(C.demand_vs_sales(monthly), width="stretch")
    c2.plotly_chart(C.bar_by_category(by_cat, "fill_rate", "Fill rate by category", fmt=".1%", x_min=0, x_max=1.0), width="stretch")

    st.markdown("### Forecast accuracy")
    metrics, test_fc = D.report("model_metrics.csv"), D.report("test_forecasts.csv", ("date",))
    if metrics is None or test_fc is None:
        st.info("Forecast reports not found. Run `python run_pipeline.py` to create them.")
        return
    if not ctx["is_default"]:
        T.note("The accuracy results below were measured on the built-in dataset's test period, not on your upload.", "warn")
    split = st.radio("Evaluation set", ["test", "validation"], horizontal=True, help="Test = the last 15% of dates, scored once. Validation was used to choose settings.")
    m = metrics[metrics["split"] == split]
    best = m.sort_values("MAE").iloc[0]
    naive = m[m["model"].str.startswith("naive")].iloc[0]
    T.kpi_row([
        T.kpi_card("Best model", "Blend", "70% Prophet + 30% XGBoost"),
        T.kpi_card("Average error (MAE)", f"{best['MAE']:.2f} units", "Per store-product-day"),
        T.kpi_card("Error vs total demand (WAPE)", f"{best['WAPE_%']:.1f}%", "Lower is better"),
        T.kpi_card("Less error than naive", f"{1 - best['MAE'] / naive['MAE']:.0%}", "Versus 'tomorrow = today'"),
    ])
    st.write("")
    c1, c2 = st.columns([3, 2])
    metric = c1.selectbox("Metric", ["MAE", "RMSE", "MAPE_%", "WAPE_%"], index=0)
    c1.plotly_chart(C.model_comparison(m, metric), width="stretch")
    c2.markdown("##### Plain-language guide")
    c2.markdown(
        "- **MAE**: on average the forecast is off by this many units a day.\n"
        "- **RMSE**: like MAE but punishes big misses more.\n"
        "- **MAPE / WAPE**: the error as a percentage of demand. WAPE is steadier when some days are small.\n"
        "- **Naive** models are the bar to beat: they just repeat yesterday or last week."
    )

    st.markdown("##### Forecast vs actual demand")
    stores = sorted(test_fc["store_id"].unique())
    s1, s2, s3 = st.columns(3)
    store = s1.selectbox("Store", stores)
    prods = sorted(test_fc.loc[test_fc["store_id"] == store, "product_id"].unique())
    prod = s2.selectbox("Product", prods)
    g = test_fc[(test_fc["store_id"] == store) & (test_fc["product_id"] == prod)]
    cat = g["category"].iloc[0]
    s3.markdown(f"**Category**<br>{cat}", unsafe_allow_html=True)
    st.plotly_chart(C.forecast_vs_actual(g, f"{store} / {prod} ({cat}), test period"), width="stretch")
    T.kpi_row([
        T.kpi_card("MAE", f"{mae(g['demand'], g['forecast']):.2f}"),
        T.kpi_card("RMSE", f"{rmse(g['demand'], g['forecast']):.2f}"),
        T.kpi_card("MAPE", f"{mape(g['demand'], g['forecast']):.1f}%"),
        T.kpi_card("WAPE", f"{wape(g['demand'], g['forecast']):.1f}%"),
    ])
    st.caption("The data is synthetic, so these numbers describe this dataset, not real-world retail accuracy.")


def page_pricing(ctx: dict, view: pd.DataFrame, rec: dict) -> None:
    k = K.summary_kpis(view)
    T.kpi_row([
        T.kpi_card("Average discount", T.fmt_pct(k["avg_discount_pct"]), "Share of list price given away"),
        T.kpi_card("Discount cost", T.fmt_money(k["discount_cost"]), "Revenue removed by discounts"),
        T.kpi_card("Promotion lift", f"{k['promo_lift']:+.0%}" if k["promo_lift"] == k["promo_lift"] else "n/a", "More units on promotion days"),
        T.kpi_card("Epidemic impact", f"{k['epidemic_impact']:+.0%}" if k["epidemic_impact"] == k["epidemic_impact"] else "n/a", "Units on epidemic vs normal days"),
    ])
    st.write("")
    st.markdown("### How discounts and promotions perform")
    st.plotly_chart(C.discount_chart(K.discount_table(view)), width="stretch")
    T.note("Volume rises at 15% but stays flat at 20% and 25%, while revenue per row falls. Discounts and promotions overlap (promotion days carry deeper discounts), so their effects cannot be fully separated.")
    st.write("")
    c1, c2 = st.columns(2)
    up = promotion_uplift(view, "category")
    c1.plotly_chart(C.bar_by_category(up.rename(columns={"uplift_%": "uplift"}), "uplift", "Demand uplift on promotion days (%)", fmt=".0f"), width="stretch")
    c2.plotly_chart(C.simple_bar(K.price_position_table(view), "price_position", "avg_units", "Units sold by price position vs competitor", y_title="Avg units per day"), width="stretch")

    with st.expander("Price elasticity (descriptive only)"):
        try:
            el = price_elasticity(view, "category")
        except KeyError:
            el = pd.DataFrame()
        if el.empty:
            st.write("Not enough data in the current view.")
        else:
            st.dataframe(el, hide_index=True, width="stretch")
        T.note("In this dataset price moves together with demand, so the estimates are positive and are not a reliable guide to what a price change would do. The app does not recommend list-price changes; it only recommends promotions and discounts.", "warn")

    st.markdown("### External factors")
    f1, f2, f3 = st.columns(3)
    f1.plotly_chart(C.simple_bar(K.driver_table(view, "season"), "season", "avg_units", "By season", y_title="Avg units per day"), width="stretch")
    f2.plotly_chart(C.simple_bar(K.driver_table(view, "weather_condition"), "weather_condition", "avg_units", "By weather", y_title="Avg units per day"), width="stretch")
    epi = K.driver_table(view.assign(epidemic_label=np.where(view["epidemic"] == 1, "Epidemic", "Normal")), "epidemic_label")
    f3.plotly_chart(C.simple_bar(epi, "epidemic_label", "avg_units", "By epidemic flag", y_title="Avg units per day"), width="stretch")

    st.markdown("### Promotion and discount recommendations")
    promo = rec["promotions"]
    promo = promo[promo["category"].isin(ctx["cats"]) & promo["store_id"].isin(ctx["stores"])]
    st.caption(f"Recommendations are for {rec['date']:%d %b %Y}, the latest date in the data, and do not depend on the period filter.")
    if promo.empty:
        st.info("No store-products in the current selection.")
        return
    changes = promo[promo["action"] == "change"]
    T.kpi_row([
        T.kpi_card("Store-products reviewed", f"{len(promo)}"),
        T.kpi_card("Changes suggested", f"{len(changes)}", f"{len(changes) / len(promo):.0%} of reviewed"),
        T.kpi_card("Avg expected profit gain", f"{changes['profit_gain_pct'].mean():.1f}%" if len(changes) else "n/a", "On suggested changes"),
        T.kpi_card("Limited by stock", f"{int(promo['inventory_limited'].sum())}", "Would sell out; replenish first"),
    ])
    st.write("")
    if len(changes):
        st.plotly_chart(C.profit_gain_bar(promo), width="stretch")
    only_changes = st.checkbox("Show only suggested changes", value=True)
    tbl = (changes if only_changes else promo).copy()
    tbl["current plan"] = np.where(tbl["current_promotion"] == 1, "promo", "no promo") + ", " + tbl["current_discount"].astype(int).astype(str) + "%"
    tbl["suggested plan"] = np.where(tbl["best_promotion"] == 1, "promo", "no promo") + ", " + tbl["best_discount"].astype(int).astype(str) + "%"
    show = tbl[["store_id", "product_id", "category", "current plan", "suggested plan", "current_demand", "best_demand", "profit_gain_pct", "inventory_limited", "explanation"]]
    st.dataframe(
        show.sort_values("profit_gain_pct", ascending=False), hide_index=True, width="stretch",
        column_config={
            "store_id": "Store", "product_id": "Product", "category": "Category",
            "current_demand": st.column_config.NumberColumn("Demand now", format="%.0f"),
            "best_demand": st.column_config.NumberColumn("Demand suggested", format="%.0f"),
            "profit_gain_pct": st.column_config.NumberColumn("Profit gain", format="%.1f%%"),
            "inventory_limited": st.column_config.CheckboxColumn("Stock-limited"),
            "explanation": st.column_config.TextColumn("Why", width="large"),
        },
    )
    T.note("Suggestions maximise expected profit using the margin and promotion-cost assumptions on the About tab. A revenue-only view (charts above) can point to a different discount level. The model learned from synthetic, observational data, so treat the results as decision support.")


def style_risk(df: pd.DataFrame):
    def cell(v):
        color = T.RISK_COLORS.get(v, "#999")
        text = "#0b0b0b" if v == "reorder now" else "#ffffff"
        return f"background-color: {color}; color: {text}; font-weight: 500;"
    return df.style.map(cell, subset=["risk"])


def page_inventory(ctx: dict, view: pd.DataFrame, rec: dict) -> None:
    inv = rec["inventory"]
    inv = inv[inv["category"].isin(ctx["cats"]) & inv["store_id"].isin(ctx["stores"])]
    st.markdown(f"### Today's inventory recommendations ({rec['date']:%d %b %Y})")
    st.caption(f"Lead time {ctx['lead_time']} days. Based on the latest date in the data, so the period filter does not change it.")
    if inv.empty:
        st.info("No store-products in the current selection.")
        return
    n = inv["risk"].value_counts()
    T.kpi_row([
        T.kpi_card("Stockout risk", f"{n.get('stockout risk', 0)}", "Will likely run out before delivery"),
        T.kpi_card("Reorder now", f"{n.get('reorder now', 0)}", "Below the order-up-to target"),
        T.kpi_card("Overstock risk", f"{n.get('overstock risk', 0)}", "Above the days-of-cover limit"),
        T.kpi_card("OK", f"{n.get('ok', 0)}", "Within the target range"),
        T.kpi_card("Units to order", f"{int(inv['suggested_order_qty'].sum()):,}", "Across all suggestions"),
    ])
    st.write("")
    c1, c2 = st.columns([2, 3])
    c1.plotly_chart(C.risk_bar(inv), width="stretch")
    by_cat = inv.groupby("category").agg(units=("suggested_order_qty", "sum")).reset_index()
    c2.plotly_chart(C.bar_by_category(by_cat, "units", "Units to order by category", fmt=",.0f"), width="stretch")

    risk_pick = st.multiselect("Show risk levels", list(RISK_ORDER), default=["stockout risk", "reorder now", "overstock risk"])
    tbl = inv[inv["risk"].isin(risk_pick)].copy()
    tbl["_o"] = tbl["risk"].map(RISK_ORDER)
    tbl = tbl.sort_values(["_o", "suggested_order_qty"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)
    tbl["service_level"] = tbl["service_level"] * 100  # shown as a percentage
    cols = ["store_id", "product_id", "category", "risk", "suggested_order_qty", "inventory_level", "in_transit", "days_of_cover", "expected_lt_demand", "order_up_to", "service_level"]
    if tbl.empty:
        st.info("Nothing in the selected risk levels.")
    else:
        event = st.dataframe(
            style_risk(tbl[cols]), hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
            column_config={
                "store_id": "Store", "product_id": "Product", "category": "Category", "risk": "Status",
                "suggested_order_qty": st.column_config.NumberColumn("Order qty", format="%d"),
                "inventory_level": st.column_config.NumberColumn("On hand", format="%d"),
                "in_transit": st.column_config.NumberColumn("In transit", format="%d"),
                "days_of_cover": st.column_config.NumberColumn("Days of cover", format="%.1f"),
                "expected_lt_demand": st.column_config.NumberColumn("Expected demand", format="%.0f", help="Demand over the lead time plus one day"),
                "order_up_to": st.column_config.NumberColumn("Target stock", format="%.0f"),
                "service_level": st.column_config.NumberColumn("Service level", format="%.1f%%"),
            },
        )
        rows = event.selection.rows
        row = tbl.iloc[rows[0]] if rows else tbl.iloc[0]
        st.markdown("**Why:** " + row["explanation"])
        if not rows:
            st.caption("Select a row to see its explanation.")
        st.download_button("Download order list (CSV)", tbl[cols + ["explanation"]].to_csv(index=False).encode(), "inventory_recommendations.csv", "text/csv")

    st.markdown("### Inventory health over time")
    k = K.summary_kpis(view)
    T.kpi_row([
        T.kpi_card("Stockout days", T.fmt_pct(k["stockout_rate"]), "Stock below the day's demand"),
        T.kpi_card("Heavy overstock days", T.fmt_pct(k["overstock_rate"]), f"Stock of {K.OVERSTOCK_MULTIPLE}x demand or more"),
        T.kpi_card("Excess inventory share", T.fmt_pct(k["excess_inventory_share"]), "Units held on overstock days"),
        T.kpi_card("Days of cover", f"{k['days_of_cover']:.1f}", "Stock / average daily sales"),
        T.kpi_card("Reorder ratio", f"{k['replenishment_ratio']:.2f}", "Units ordered / units sold"),
    ])
    st.write("")
    monthly = K.monthly_trend(view)
    h1, h2 = st.columns(2)
    h1.plotly_chart(C.rate_trend(monthly), width="stretch")
    cs = K.kpis_by(view, ["category", "store_id"])
    h2.plotly_chart(C.heatmap(cs, "category", "store_id", "stockout_rate", "Stockout-day rate by category and store"), width="stretch")
    T.note("These history KPIs look back at what already happened. The risk flags above look forward over the supplier lead time, so the two are measured differently on purpose.")

    with st.expander("How the recommended settings were chosen"):
        per_cat = settings_for(rec["settings"], ctx["lead_time"])
        if per_cat is not None:
            st.dataframe(per_cat.rename(columns={"service_level": "Service level", "overstock_days": "Overstock limit (days)"}), hide_index=True, width="stretch")
        grid = D.report("inventory_backtest_grid.csv")
        if grid is not None:
            c = st.selectbox("Category", sorted(grid["category"].unique()), key="cost_cat")
            lt_options = sorted(grid["lead_time"].unique())
            lt = min(lt_options, key=lambda x: abs(x - ctx["lead_time"]))
            st.plotly_chart(C.cost_curve(grid, c, lt), width="stretch")
        st.caption("Each setting was picked by replaying the ordering policy over the test period and choosing the service level with the lowest holding plus shortage cost.")


def page_data(ctx: dict, view: pd.DataFrame) -> None:
    df = ctx["df"]
    st.markdown("### Data quality")
    q = D.quality_report(df)
    q["status"] = np.where(q["failed_records"] == 0, "Pass", "Fail")
    c1, c2 = st.columns([2, 3])
    c1.metric("Rows", f"{len(df):,}")
    c1.metric("Period", f"{df['date'].min():%d %b %Y} to {df['date'].max():%d %b %Y}")
    c1.metric("Stores x products", f"{df['store_id'].nunique()} x {df['product_id'].nunique()}")
    c2.dataframe(q, hide_index=True, width="stretch", height=300)
    for msg in ctx["messages"]:
        st.warning(msg)
    st.markdown("### Preview and export")
    st.dataframe(view.head(500), hide_index=True, width="stretch")
    st.download_button("Download filtered data (CSV)", view.to_csv(index=False).encode(), "filtered_sales_data.csv", "text/csv")
    st.markdown("### Upload your own data")
    st.markdown("The CSV needs these 16 columns. Names are matched loosely (`Store ID` works as `store_id`), and each store-product needs at least 29 days of history.")
    st.code(", ".join(REQUIRED_COLUMNS))
    st.download_button("Download CSV template", D.template_csv(), "sales_template.csv", "text/csv")
    st.caption("Uploaded data is analysed with the model trained on the built-in dataset. Store-products the model has not seen use a simpler fallback, so treat their forecasts with care.")


def page_about(ctx: dict, rec: dict) -> None:
    st.markdown("### About this app")
    st.markdown(
        "Retail Decision Desk turns historical sales, price and stock data into forecasts and recommendations for category managers. "
        "It **recommends**; it never changes prices or places orders by itself."
    )
    st.markdown("##### KPI definitions")
    st.markdown(
        "| KPI | Meaning |\n|---|---|\n"
        "| Net revenue | Units sold x price x (1 - discount) |\n"
        "| Fill rate | Units sold (capped at demand) / demand |\n"
        "| Revenue opportunity | Unmet units x net price. Upper estimate, not proven lost sales |\n"
        "| Stockout day | Stock on hand below that day's demand |\n"
        "| Heavy overstock day | Stock on hand at least 5x that day's demand |\n"
        "| Days of cover | Total stock / total units sold |\n"
        "| Promotion lift | Avg units on promotion days / avg units on other days - 1 |\n"
        "| Risk flag (inventory) | Forward-looking: stock plus orders in transit versus expected demand over the lead time |"
    )
    st.markdown("##### Business assumptions (editable in `src/business_assumptions.py`)")
    a = rec["assumptions"].rename(columns={"gross_margin": "Gross margin", "holding_rate_year": "Holding cost / year", "spoilage_per_day": "Spoilage / day"})
    st.dataframe(a, width="stretch")
    st.caption("The dataset has no cost, margin or lead-time data, so these are documented benchmark-style assumptions. Promotion cost is 10% of the promoted day's revenue.")
    st.markdown("##### Limitations")
    st.markdown(
        "- The built-in dataset is **synthetic**. Accuracy and profit figures describe this dataset, not real retail performance.\n"
        "- Price follows demand in this data, so price elasticity is shown as descriptive only and list prices are never recommended.\n"
        "- Promotion and discount suggestions come from a model trained on observational data: they are associations, not proven causal effects.\n"
        "- Recommendations are computed for the latest date in the data."
    )


# ======================================================================= main
def main() -> None:
    ctx = sidebar()
    st.title("Retail Decision Desk")
    if ctx["df"] is None:
        for msg in ctx["messages"]:
            st.error(msg)
        st.info("Choose a data source in the sidebar to get started.")
        return

    view = K.apply_filters(ctx["df"], ctx["start"], ctx["end"], ctx["cats"], ctx["stores"])
    badge = "Synthetic dataset" if ctx["is_default"] else "Your uploaded data"
    st.caption(f"{badge} | {ctx['start']:%d %b %Y} to {ctx['end']:%d %b %Y} | {view['store_id'].nunique()} store(s), {view['category'].nunique()} categor{'y' if view['category'].nunique() == 1 else 'ies'} | {len(view):,} rows")
    for msg in ctx["messages"]:
        st.warning(msg)
    if view.empty:
        st.warning("No data matches these filters. Widen the period or select more categories or stores.")
        return

    try:
        rec = D.recommendations(ctx["df"], ctx["lead_time"], ctx["service_level"], ctx["overstock_days"])
    except Exception as exc:  # noqa: BLE001 - keep the rest of the app usable
        rec = None
        st.error(f"Recommendations could not be computed: {exc}")

    tabs = st.tabs(["Overview", "Demand & forecast", "Pricing & promotions", "Inventory", "Data", "About"])
    with tabs[0]:
        page_overview(ctx, view)
    with tabs[1]:
        page_demand(ctx, view)
    with tabs[2]:
        if rec is None:
            st.info("Recommendations are unavailable.")
        else:
            page_pricing(ctx, view, rec)
    with tabs[3]:
        if rec is None:
            st.info("Recommendations are unavailable.")
        else:
            page_inventory(ctx, view, rec)
    with tabs[4]:
        page_data(ctx, view)
    with tabs[5]:
        if rec is not None:
            page_about(ctx, rec)


main()
