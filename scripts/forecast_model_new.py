"""
Sprint 3: Sales Forecasting Model
Project: Customer Sales & Behaviour Prediction System
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np
from datetime import timedelta

from sqlalchemy import create_engine, text
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 0. Project paths — force the project root onto sys.path
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR   = os.path.dirname(SCRIPT_DIR)   # one level up = project root

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

EXPORT_DIR = os.path.join(BASE_DIR, "data", "exports")
os.makedirs(EXPORT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Database connection
# ---------------------------------------------------------------------------
try:
    from database.db_config import get_engine
    engine = get_engine()
    print("[INFO] Connected to MySQL via db_config.py")
except Exception as e:
    print(f"[ERROR] Could not connect via db_config.py: {e}")
    print("[INFO] Check that database/db_config.py exists and credentials are correct.")
    sys.exit(1)

# ---------------------------------------------------------------------------
# 2. Data Prep
# ---------------------------------------------------------------------------
print("\n[STEP 1/5] Fetching & aggregating sales data from DB ...")

SALES_QUERY = text("""
    SELECT
        DATE(invoice_date)              AS sale_date,
        SUM(quantity * unit_price)      AS total_sales
    FROM retail_sales
    WHERE quantity   > 0
      AND unit_price > 0
      AND customer_id IS NOT NULL
    GROUP BY DATE(invoice_date)
    ORDER BY sale_date
""")

with engine.connect() as conn:
    df_raw = pd.read_sql(SALES_QUERY, conn)

df_raw["sale_date"]   = pd.to_datetime(df_raw["sale_date"])
df_raw["total_sales"] = pd.to_numeric(df_raw["total_sales"], errors="coerce").fillna(0.0)

print(f"   -> Raw rows fetched  : {len(df_raw):,}")
print(f"   -> Date range        : {df_raw['sale_date'].min().date()} -> {df_raw['sale_date'].max().date()}")

# ---------------------------------------------------------------------------
# 3. Resampling
# ---------------------------------------------------------------------------
print("\n[STEP 2/5] Resampling time series to daily frequency ...")

df_ts = (
    df_raw
    .set_index("sale_date")
    .resample("D")
    .sum()
    .rename(columns={"total_sales": "Actual_Sales"})
    .fillna(0.0)
    .reset_index()
    .rename(columns={"sale_date": "Date"})
)

print(f"   -> Total calendar days: {len(df_ts)}")
print(f"   -> Zero-sales days    : {(df_ts['Actual_Sales'] == 0).sum()} (filled with 0)")

# ---------------------------------------------------------------------------
# 4. Feature Engineering
# ---------------------------------------------------------------------------
print("\n[STEP 3/5] Engineering features ...")

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy().sort_values("Date").reset_index(drop=True)
    d["DayOfWeek"]  = d["Date"].dt.dayofweek
    d["Month"]      = d["Date"].dt.month
    d["DayOfYear"]  = d["Date"].dt.dayofyear
    d["WeekOfYear"] = d["Date"].dt.isocalendar().week.astype(int)
    d["Lag_1"]      = d["Actual_Sales"].shift(1)
    d["Lag_7"]      = d["Actual_Sales"].shift(7)
    d["Rolling_7"]  = d["Actual_Sales"].shift(1).rolling(7).mean()
    d["Rolling_14"] = d["Actual_Sales"].shift(1).rolling(14).mean()
    return d

df_feat  = build_features(df_ts)
df_model = df_feat.dropna().copy()
print(f"   -> Rows after lag drop: {len(df_model):,}")

# ---------------------------------------------------------------------------
# 5. Train / Test & Model
# ---------------------------------------------------------------------------
print("\n[STEP 4/5] Training RandomForestRegressor ...")

FEATURE_COLS = ["DayOfWeek", "Month", "DayOfYear", "WeekOfYear",
                "Lag_1", "Lag_7", "Rolling_7", "Rolling_14"]
TARGET_COL   = "Actual_Sales"

split_idx        = int(len(df_model) * 0.80)
X_train, y_train = df_model.iloc[:split_idx][FEATURE_COLS], df_model.iloc[:split_idx][TARGET_COL]
X_test,  y_test  = df_model.iloc[split_idx:][FEATURE_COLS], df_model.iloc[split_idx:][TARGET_COL]

model = RandomForestRegressor(
    n_estimators=200, max_depth=10,
    min_samples_leaf=3, random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)

y_pred_test = model.predict(X_test)
print(f"   -> Test MAE  : {mean_absolute_error(y_test, y_pred_test):,.2f}")
print(f"   -> Test RMSE : {np.sqrt(mean_squared_error(y_test, y_pred_test)):,.2f}")

# ---------------------------------------------------------------------------
# 6. 30-Day Forecast
# ---------------------------------------------------------------------------
print("\n[STEP 5/5] Generating 30-day forecast ...")

last_date     = df_ts["Date"].max()
history_sales = list(df_ts["Actual_Sales"].values)
forecast_rows = []

for i in range(1, 31):
    fdate      = last_date + timedelta(days=i)
    lag_1      = history_sales[-1]
    lag_7      = history_sales[-7]  if len(history_sales) >= 7  else 0.0
    rolling_7  = np.mean(history_sales[-7:])  if len(history_sales) >= 7  else lag_1
    rolling_14 = np.mean(history_sales[-14:]) if len(history_sales) >= 14 else rolling_7

    pred = max(0.0, model.predict(pd.DataFrame([{
        "DayOfWeek": fdate.dayofweek, "Month": fdate.month,
        "DayOfYear": fdate.timetuple().tm_yday, "WeekOfYear": fdate.isocalendar()[1],
        "Lag_1": lag_1, "Lag_7": lag_7, "Rolling_7": rolling_7, "Rolling_14": rolling_14,
    }]))[0])
    history_sales.append(pred)
    forecast_rows.append({"Date": fdate, "Actual_Sales": None, "Predicted_Sales": round(pred, 2)})

df_forecast = pd.DataFrame(forecast_rows)

# ---------------------------------------------------------------------------
# 7. Combine & Export
# ---------------------------------------------------------------------------
df_hist = df_ts[["Date", "Actual_Sales"]].copy()
df_hist = df_hist[df_hist["Date"] >= df_model["Date"].min()]
df_hist_feat = build_features(df_hist).dropna()
df_hist["Predicted_Sales"] = None
df_hist.loc[df_hist_feat.index, "Predicted_Sales"] = model.predict(df_hist_feat[FEATURE_COLS]).round(2)

df_export = pd.concat([df_hist, df_forecast], ignore_index=True)
df_export["Date"]            = pd.to_datetime(df_export["Date"]).dt.strftime("%Y-%m-%d")
df_export["Actual_Sales"]    = pd.to_numeric(df_export["Actual_Sales"],    errors="coerce")
df_export["Predicted_Sales"] = pd.to_numeric(df_export["Predicted_Sales"], errors="coerce")

OUTPUT_PATH = os.path.join(EXPORT_DIR, "sales_forecast.csv")
df_export.to_csv(OUTPUT_PATH, index=False)

print(f"\n[DONE] Saved -> {OUTPUT_PATH}")
print(f"   -> Historical rows : {len(df_hist):,}")
print(f"   -> Forecast rows   : {len(df_forecast)}")
print(f"   -> Total rows      : {len(df_export):,}")
