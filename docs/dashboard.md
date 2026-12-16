# Dashboard (Streamlit)

```bash
pip install -r requirements.txt
streamlit run app.py
```

The trained model (`models/demand_model.joblib`) and `reports/*.csv` are in the repo, so no training is needed.
The first load takes about 15 seconds (Prophet "what if" predictions); results are cached afterwards.

## Layout

| File | Role |
|---|---|
| `app.py` | Page layout and sidebar. Calls the functions below, holds no business logic. |
| `src/dashboard/kpis.py` | KPI definitions (same as the Power BI guide), filters, period comparison. |
| `src/dashboard/charts.py` | Plotly figures. |
| `src/dashboard/theme.py` | Palette, CSS, KPI cards. |
| `src/dashboard/data_access.py` | Cached wrappers around `src/app_api.py`, CSV upload parsing. |
| `tests/test_dashboard.py` | KPI reference values, recommendation rules re-derived independently, upload paths. |

## Tabs
Overview, Demand & forecast, Pricing & promotions, Inventory, Data (quality, upload template), About (definitions, assumptions, limitations).

## Things to keep in mind
- Recommendations are computed for the latest date in the data and ignore the period filter.
- History KPIs (stockout days, overstock days) look backwards; the risk flags look forward over the lead time. They are different measures on purpose.
- Net revenue is calculated: `units_sold x price x (1 - discount)`. The data has no revenue column.
- The data is synthetic; price elasticity is shown as descriptive only and list prices are never recommended.
