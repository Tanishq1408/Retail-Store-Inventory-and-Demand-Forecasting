"""Cached data access for the Streamlit app (wraps src.app_api; no business logic here)."""
from __future__ import annotations

import io
import logging
import warnings

import pandas as pd
import streamlit as st

from src.app_api import load_default_data, run_recommendations, validate_upload
from src.config import REPORTS_DIR
from src.data.ingestion import REQUIRED_COLUMNS, validate

for _name in ("cmdstanpy", "prophet"):
    logging.getLogger(_name).setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=FutureWarning)


@st.cache_data(show_spinner="Loading data...")
def default_data() -> pd.DataFrame:
    return load_default_data()


@st.cache_data(show_spinner="Checking your file...")
def parse_upload(file_bytes: bytes) -> tuple[pd.DataFrame | None, list[str]]:
    """Read and validate an uploaded CSV. Returns (clean frame or None, messages for the user)."""
    try:
        raw = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig", skipinitialspace=True)
    except Exception as exc:  # noqa: BLE001 - show any parse problem to the user
        return None, [f"Could not read the file as CSV: {exc}"]
    return validate_upload(raw)


@st.cache_data(show_spinner="Running forecasts and recommendations (about 15 seconds)...", max_entries=6)
def recommendations(df: pd.DataFrame, lead_time: int, service_level: float | None, overstock_days: int | None) -> dict:
    return run_recommendations(df, lead_time_days=lead_time, service_level=service_level, overstock_days=overstock_days)


@st.cache_data(show_spinner=False)
def report(name: str, parse_dates: tuple[str, ...] = ()) -> pd.DataFrame | None:
    path = REPORTS_DIR / name
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=list(parse_dates) or False)


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    return validate(df)


def template_csv() -> bytes:
    """Empty CSV with the required column names and one example row."""
    example = {
        "date": "2024-01-31", "store_id": "S001", "product_id": "P0001", "category": "Electronics", "region": "North",
        "inventory_level": 250, "units_sold": 90, "units_ordered": 0, "price": 70.0, "discount": 10,
        "weather_condition": "Sunny", "promotion": 0, "competitor_pricing": 72.0, "season": "Winter", "epidemic": 0, "demand": 100,
    }
    return pd.DataFrame([example], columns=REQUIRED_COLUMNS).to_csv(index=False).encode()
