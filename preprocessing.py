"""
preprocessing.py
================
Single source of truth for feature engineering.

The SAME functions are used while training (train_model.py) and while
serving live predictions (app.py).  This guarantees that a booking
entered in the Streamlit UI is transformed into *exactly* the feature
vector the model was trained on — the most common cause of broken ML
deployments is a train/serve preprocessing mismatch, and sharing this
module eliminates it.

Pipeline (mirrors the original training notebook, with two principled
fixes that are documented in the README):

    raw booking
      -> haversine trip distance (km)
      -> lead time in minutes (trip_start - booking_time)
      -> calendar features for BOTH timestamps (day / month / weekday
         vs weekend / day-session)
      -> pickup-zone cancellation risk bucket (target-encoded, fitted
         on training data only)
      -> one-hot encode the categorical columns and align to the
         exact training feature set
"""

from __future__ import annotations
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Column groups
# --------------------------------------------------------------------------- #
# Numeric features that are passed straight through to the model.
NUMERIC_FEATURES = [
    "online_booking",
    "mobile_site_booking",
    "traveltype_pointtopoint",
    "traveltype_hourly",
    "distance",
    "time_diff",
]

# Categorical features that get one-hot encoded (drop_first=True).
CATEGORICAL_FEATURES = [
    "from_area_risk",
    "from_date_day",
    "booking_created_day",
    "from_date_month",
    "booking_created_month",
    "from_date_week",
    "booking_created_week",
    "from_date_session",
    "booking_created_session",
]

SESSION_LABELS = [
    "Early Morning", "Morning", "Afternoon",
    "Evening", "Night", "Late Night",
]

# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (vectorised, dependency-free).

    Matches geopy's geodesic distance to within ~0.3% over the short
    urban hops in this dataset, while keeping the deployed app light
    (no geopy / GEOS install needed on Streamlit Cloud).
    """
    lat1 = np.radians(np.asarray(lat1, dtype="float64"))
    lon1 = np.radians(np.asarray(lon1, dtype="float64"))
    lat2 = np.radians(np.asarray(lat2, dtype="float64"))
    lon2 = np.radians(np.asarray(lon2, dtype="float64"))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 6371.0088 * 2.0 * np.arcsin(np.sqrt(a))


def _session_from_hour(hour: pd.Series) -> pd.Series:
    """Map an hour-of-day (0-23) to a coarse day-session label.

    Unparseable timestamps (NaT -> NaN hour) fall through to NaN so they
    can be mode-imputed later, rather than becoming a spurious category.
    """
    result = pd.Series(np.nan, index=hour.index, dtype=object)
    bins = [
        (hour.between(5, 8), "Early Morning"),
        (hour.between(9, 12), "Morning"),
        (hour.between(13, 16), "Afternoon"),
        (hour.between(17, 20), "Evening"),
        ((hour.between(21, 23)) | (hour == 0), "Night"),
        (hour.between(1, 4), "Late Night"),
    ]
    for mask, label in bins:
        result[mask.fillna(False)] = label
    return result


def _risk_bucket(rate: pd.Series) -> pd.Series:
    """Turn a per-area cancellation *rate* into a 3-level risk label."""
    conds = [
        rate.between(0.00, 0.33),
        rate.between(0.34, 0.66),
        rate.between(0.67, 1.00),
    ]
    labels = ["Low Risk Zone", "Medium Risk Zone", "High Risk Zone"]
    return pd.Series(np.select(conds, labels, default="Low Risk Zone"), index=rate.index)


# --------------------------------------------------------------------------- #
# Fit: learn the statistics we need from the TRAINING data only
# --------------------------------------------------------------------------- #
def fit_artifacts(df: pd.DataFrame, target_col: str = "Car_Cancellation") -> dict:
    """Learn every statistic the transform depends on, from training rows only.

    Returns a plain dict (easy to pickle) holding medians for imputation,
    the pickup-zone -> cancellation-rate map (target encoding), zone
    centroids for the UI, and the global base rate as a fallback.
    """
    df = df.copy()

    art: dict = {}

    # --- medians for coordinate imputation (computed on raw lat/long) ----
    art["from_lat_median"] = float(df["from_lat"].median())
    art["from_long_median"] = float(df["from_long"].median())
    art["to_lat_median"] = float(df["to_lat"].median())
    art["to_long_median"] = float(df["to_long"].median())

    # --- target-encoded pickup-zone risk --------------------------------
    # NOTE: the original notebook intended a per-area cancellation rate but
    # an index-alignment bug collapsed almost every area to 0.  We compute
    # it the intended way here (group rate via .map), on the training split
    # only, so no test-set information leaks into the features.
    grp = df.groupby("from_area_id")[target_col]
    area_rate = (grp.sum() / grp.count()).round(2)
    art["area_rate_map"] = {int(k): float(v) for k, v in area_rate.items()}
    art["global_rate"] = float(df[target_col].mean())

    # --- per-zone centroids + metadata for the UI dropdowns -------------
    zone_meta = (
        df.groupby("from_area_id")
        .agg(
            lat=("from_lat", "median"),
            lng=("from_long", "median"),
            trips=("from_area_id", "size"),
        )
        .reset_index()
    )
    zone_meta["rate"] = zone_meta["from_area_id"].map(art["area_rate_map"]).fillna(art["global_rate"])
    art["zone_meta"] = zone_meta.to_dict(orient="records")

    # Medians for lead time + categorical modes are learned after the first
    # feature build (they need the engineered columns), so we do a dry run.
    feat = engineer_features(df, art)
    art["time_diff_median"] = float(feat["time_diff"].median())
    art["categorical_modes"] = {
        c: (feat[c].mode().iloc[0] if not feat[c].mode().empty else "Unknown")
        for c in CATEGORICAL_FEATURES
    }
    return art


# --------------------------------------------------------------------------- #
# Engineer: raw rows -> tidy numeric + categorical-string columns
# --------------------------------------------------------------------------- #
def engineer_features(df: pd.DataFrame, art: dict) -> pd.DataFrame:
    """Build all model features (still as readable columns, pre one-hot)."""
    df = df.copy()

    # ---- coordinate imputation -----------------------------------------
    for col, key in [
        ("from_lat", "from_lat_median"),
        ("from_long", "from_long_median"),
        ("to_lat", "to_lat_median"),
        ("to_long", "to_long_median"),
    ]:
        if col in df.columns:
            df[col] = df[col].fillna(art.get(key, df[col].median()))

    out = pd.DataFrame(index=df.index)

    # ---- booking-channel flags -----------------------------------------
    out["online_booking"] = df.get("online_booking", 0).astype(int)
    out["mobile_site_booking"] = df.get("mobile_site_booking", 0).astype(int)

    # ---- travel-type one-hot (point-to-point = 2, hourly = 3) ----------
    tt = df["travel_type_id"].astype(int)
    out["traveltype_pointtopoint"] = (tt == 2).astype(int)
    out["traveltype_hourly"] = (tt == 3).astype(int)

    # ---- trip distance --------------------------------------------------
    out["distance"] = haversine_km(df["from_lat"], df["from_long"], df["to_lat"], df["to_long"])

    # ---- timestamps -----------------------------------------------------
    fd = pd.to_datetime(df["from_date"], errors="coerce", dayfirst=True)
    bc = pd.to_datetime(df["booking_created"], errors="coerce", dayfirst=True)

    # lead time (minutes between booking and trip start)
    out["time_diff"] = (fd - bc).dt.total_seconds() / 60.0

    # calendar features for both timestamps
    out["from_date_day"] = fd.dt.day_name()
    out["booking_created_day"] = bc.dt.day_name()
    out["from_date_month"] = fd.dt.month_name()
    out["booking_created_month"] = bc.dt.month_name()
    out["from_date_week"] = np.where(fd.dt.dayofweek >= 5, "Weekend", "Weekday")
    out["booking_created_week"] = np.where(bc.dt.dayofweek >= 5, "Weekend", "Weekday")
    out["from_date_session"] = _session_from_hour(fd.dt.hour)
    out["booking_created_session"] = _session_from_hour(bc.dt.hour)

    # ---- pickup-zone risk bucket (target-encoded) ----------------------
    rate = df["from_area_id"].map(art["area_rate_map"]).fillna(art.get("global_rate", 0.0))
    out["from_area_risk"] = _risk_bucket(rate)

    return out


# --------------------------------------------------------------------------- #
# Transform: engineered columns -> final aligned model matrix
# --------------------------------------------------------------------------- #
def transform(df: pd.DataFrame, art: dict) -> pd.DataFrame:
    """Full raw -> model-ready matrix, aligned to the trained feature set."""
    feat = engineer_features(df, art)

    # impute lead time + categorical NaNs using learned statistics
    if "time_diff_median" in art:
        feat["time_diff"] = feat["time_diff"].fillna(art["time_diff_median"])
    for c in CATEGORICAL_FEATURES:
        mode = art.get("categorical_modes", {}).get(c, "Unknown")
        feat[c] = feat[c].fillna(mode)

    # one-hot encode the categorical block (drop_first matches the notebook)
    dummies = pd.get_dummies(feat[CATEGORICAL_FEATURES], drop_first=True)
    X = pd.concat([feat[NUMERIC_FEATURES], dummies], axis=1)

    # align to the exact training columns (this is what makes serving safe)
    if "feature_columns" in art:
        X = X.reindex(columns=art["feature_columns"], fill_value=0)

    return X.astype("float64")
