"""
forecast_model.py
Forecasting with RandomForestRegressor + GridSearchCV"""

import pandas as pd
import numpy as np
import os
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sqlalchemy import text
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'database'))
from database.db_config import get_engine

warnings.filterwarnings("ignore")

# Constants
OUTPUT_DIR    = os.path.join(os.path.dirname(__file__), '..', 'data', 'exports')
OUTPUT_FILE   = os.path.join(OUTPUT_DIR, 'new.sales_forecast.csv')
FORECAST_DAYS = 30
RANDOM_STATE  = 42

PARAM_GRID = {
    "n_estimators": [200, 300, 400],
    "max_depth": [5, 10, 15, None],
    "min_samples_split": [5, 10],
}

# ── UK Public Holidays (dataset covers Dec 2010 – Dec 2011) 
UK_HOLIDAYS = pd.to_datetime([
    # 2010
    "2010-12-24", "2010-12-25", "2010-12-26", "2010-12-27",
    "2010-12-28", "2010-12-31",
    # 2011
    "2011-01-01", "2011-01-03",   # New Year's (+ bank holiday substitute)
    "2011-04-22", "2011-04-25",   # Good Friday, Easter Monday
    "2011-04-29",                  # Royal Wedding
    "2011-05-02", "2011-05-30",   # Early May BH, Spring BH
    "2011-08-29",                  # Summer Bank Holiday
    "2011-12-24", "2011-12-25", "2011-12-26", "2011-12-27",
])


# 1. DATA PREP — Pull daily sales from SQL

def load_daily_sales(engine) -> pd.Series:
    query = text("""
        SELECT
            DATE(invoice_date)          AS sale_date,
            SUM(quantity * unit_price)  AS total_sales
        FROM sales_transactions
        WHERE quantity   > 0
          AND unit_price > 0
        GROUP BY DATE(invoice_date)
        ORDER BY sale_date
    """)
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, parse_dates=["sale_date"])

    df = df.set_index("sale_date")["total_sales"]
    print(f"[INFO] Raw daily records : {len(df)}")
    print(f"[INFO] Date range        : {df.index.min().date()} → {df.index.max().date()}")
    return df


# 2. RESAMPLING — Fill missing dates with 0
def resample_daily(series: pd.Series) -> pd.Series:
    full_range = pd.date_range(start=series.index.min(),
                               end=series.index.max(), freq="D")
    # series = series.reindex(full_range)
    # series = series.ffill().bfill()
    series = series.reindex(full_range, fill_value=0)
    print(f"[INFO] After resampling  : {len(series)} daily records (gaps → 0)")
    return series


# 3. FEATURE ENGINEERING

def build_features(series: pd.Series) -> pd.DataFrame:
    """
    Feature set:
      Original  │ DayOfWeek, Month, Lag_1, Lag_7
      Level 2   │ Is_Weekend, Is_Holiday, Lag_14, Lag_30

    Is_Weekend  : 1 if Saturday or Sunday, else 0.
                  Retail behaviour differs significantly on weekends —
                  one boolean can rival multi-parameter engineered features.

    Is_Holiday  : 1 if date falls on a UK public holiday, else 0.
                  Without this flag, Christmas Eve / Boxing Day spikes appear
                  as unexplained outliers and inflate model error.

    Lag_14      : Sales 14 days ago — captures bi-weekly pay cycles and
                  mid-month purchasing rhythms invisible to Lag_7.

    Lag_30      : Sales 30 days ago — captures monthly seasonality and
                  pay-day effects.  Critical for retail forecasting.

    Note: Lag_30 requires 30 days of history before being non-null.
          dropna() removes these initial rows automatically.
    """
    df = pd.DataFrame({"Date": series.index, "Total_Sales": series.values})
    df = df.set_index("Date")

    # Original features
    df["DayOfWeek"] = df.index.dayofweek          # 0 = Monday, 6 = Sunday
    df["Month"]     = df.index.month
    df["Lag_1"]     = df["Total_Sales"].shift(1)
    df["Lag_7"]     = df["Total_Sales"].shift(7)
    df["Was_Zero"] = (df["Total_Sales"] == 0).astype(int)
    df["Is_Spike"] = (df["Total_Sales"] > 50000).astype(int)

    #  Level 2: Is_Weekend
    df["Is_Weekend"] = (df.index.dayofweek >= 5).astype(int)

    #  Level 2: Is_Holiday 
    df["Is_Holiday"] = df.index.isin(UK_HOLIDAYS).astype(int)
    holiday_count = df["Is_Holiday"].sum()
    print(f"[INFO] Holiday flags     : {holiday_count} dates flagged in training data")

    #  Level 2: Lag_14 and Lag_30
    df["Lag_14"] = df["Total_Sales"].shift(14)
    df["Lag_30"] = df["Total_Sales"].shift(30)
    df["Rolling_7"] = df["Total_Sales"].rolling(7).mean()
    df["Rolling_Max_7"] = df["Total_Sales"].rolling(7).max()
    df["Trend"] = np.arange(len(df))

    df = df.dropna()    # Removes first 30 rows (lag warm-up period)
    print(f"[INFO] Feature matrix    : {df.shape}  (dropped 30 lag warm-up rows)")

    #  Feature summary 
    print("\n[INFO] Feature set:")
    features = [c for c in df.columns if c != "Total_Sales"]
    for f in features:
        print(f"         {f}")

    return df


# 4. HYPERPARAMETER TUNING — GridSearchCV 

def tune_model(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestRegressor:
    print("\n[INFO] Starting GridSearchCV (TimeSeriesSplit, 5 folds)...")
    tscv       = TimeSeriesSplit(n_splits=5)
    base_rf    = RandomForestRegressor(
        random_state=RANDOM_STATE,
        n_jobs=-1,
        max_features="sqrt"
        )

    grid_search = GridSearchCV(
        estimator  = base_rf,
        param_grid = PARAM_GRID,
        cv         = tscv,
        scoring    = "neg_mean_absolute_error",
        verbose    = 1,
        n_jobs     = -1,
        refit      = True,
    )
    grid_search.fit(X_train, y_train)

    best_params = grid_search.best_params_
    best_mae    = -grid_search.best_score_

    print(f"\n[RESULT] Best parameters : {best_params}")
    print(f"[RESULT] Best CV MAE     : £{best_mae:,.2f}")

    _explain_parameters(best_params, best_mae, list(X_train.columns))
    return grid_search.best_estimator_


def _explain_parameters(params: dict, mae: float, features: list):
    n_est  = params.get("n_estimators")
    depth  = params.get("max_depth")
    split  = params.get("min_samples_split", 2)
    depth_str = str(depth) if depth else "None (unlimited)"

    explanation = f"""

    MODEL PARAMETER EXPLANATION — Level 2 Feature Set      

                                                              
  Best CV MAE   : £{mae:>10,.2f}                              
  Features used : {len(features)} total                                    
    {", ".join(features[:4])}        
    {", ".join(features[4:])}         
                                                              
  n_estimators = {n_est}                                         
    {n_est} trees was optimal. The expanded feature set (8 vs  
    4 columns) gives each tree more axes to split on, so      
    the ensemble may need more trees to fully utilise the      
    new holiday and weekend signals.                          
                                                              
  max_depth = {depth_str:<10}                                  
    {'Unlimited depth selected: the Is_Holiday column is a rare' if not depth else f'Depth capped at {depth}: prevents overfitting on'}
    {'binary signal (few 1s among many 0s). Deep trees let the' if not depth else ' rare Is_Holiday spikes — forces the model to learn'}
    {'model learn the exact spike value without penalising    ' if not depth else ' holiday magnitude from Lag features instead.      '}
    {'adjacent dates. Unlimited is safe here — the lag features' if not depth else ''}
    {'act as the regulariser.                                 ' if not depth else ''}
                                                              
  min_samples_split = {split}                                    
    Nodes split only when {split}+ samples exist. With holiday      flags (rare 1s), a low value might create splits on 1-2   
    holiday days and overfit to their exact sales value.      
                                                              
  TimeSeriesSplit (5-fold) prevents future data leakage.      
  Lag_30 means we discard first 30 rows — this is expected.   
                                                              

"""
    print(explanation)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    exp_path = os.path.join(OUTPUT_DIR, "model_explanation.txt")
    with open(exp_path, "w", encoding="utf-8") as f:
        f.write(explanation)
    print(f"[INFO] Explanation saved → {exp_path}")



# 5. FEATURE IMPORTANCE — plot which features the model relies on most

def plot_feature_importance(model: RandomForestRegressor, feature_names: list):
    importances = model.feature_importances_
    fi_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    fi_df = fi_df.sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#C0392B" if "Holiday" in f or "Weekend" in f
              else "#4BACC6" if "Lag" in f
              else "#1F4E79"
              for f in fi_df["Feature"]]

    ax.barh(fi_df["Feature"], fi_df["Importance"], color=colors, edgecolor="white")
    ax.set_title("Feature Importance — Level 2 Model", fontsize=13)
    ax.set_xlabel("Importance Score")
    ax.grid(True, linestyle="--", alpha=0.4, axis="x")

    # Legend
    from matplotlib.patches import Patch
    legend = [
        Patch(color="#C0392B", label="Level 2: behavioural flags"),
        Patch(color="#4BACC6", label="Level 2: long-memory lags"),
        Patch(color="#1F4E79", label="Original features"),
    ]
    ax.legend(handles=legend, loc="lower right", fontsize=9)
    plt.tight_layout()

    plot_path = os.path.join(OUTPUT_DIR, "feature_importance.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[INFO] Feature importance plot → {plot_path}")


# 6. GENERATE FORECAST — Autoregressive rolling 30-day prediction

def generate_forecast(model, feature_df: pd.DataFrame,
                      series: pd.Series, feature_cols: list) -> pd.DataFrame:
    """
    Rolling forecast: each predicted day feeds back as Lag_1, Lag_7,
    Lag_14, Lag_30 for subsequent days.
    Is_Weekend and Is_Holiday are computed deterministically from the date.
    """

  
    last_date  = feature_df.index[-1]
    last_sales = list(series.values)   # full history for lag lookups

    forecast_records = []
    for i in range(1, FORECAST_DAYS + 1):
        future_date = last_date + pd.Timedelta(days=i)

        # Lags — use previous predictions once we've generated them
        lag_1  = last_sales[-1]
        lag_7  = last_sales[-7]  if len(last_sales) >= 7  else 0
        lag_14 = last_sales[-14] if len(last_sales) >= 14 else 0
        lag_30 = last_sales[-30] if len(last_sales) >= 30 else 0

        rolling_7 = np.mean(last_sales[-7:]) if len(last_sales) >= 7 else 0
        rolling_max_7 = max(last_sales[-7:]) if len(last_sales) >= 7 else 0
        trend = len(last_sales)  # simple time index

        row = {
            "DayOfWeek" : future_date.dayofweek,
            "Month"     : future_date.month,
            "Lag_1"     : lag_1,
            "Lag_7"     : lag_7,
            "Was_Zero"  : int(lag_1 == 0), 
            "Is_Spike": int(lag_1 > 50000),
            "Is_Weekend": int(future_date.dayofweek >= 5),
            "Is_Holiday": int(future_date in UK_HOLIDAYS),
            "Lag_14"    : lag_14,
            "Lag_30"    : lag_30,
            "Rolling_7" : rolling_7, 
            "Rolling_Max_7": rolling_max_7,  
            "Trend"     : trend        
        }

        pred = model.predict(pd.DataFrame([row])[feature_cols])[0]
        pred = np.expm1(pred) # inverse of log1p
        # pred = pred ** 2  # inverse of sqrt transformation
        pred = max(pred, 0)
        last_sales.append(pred)
        forecast_records.append({"Date": future_date, "Predicted_Sales": pred})

    return pd.DataFrame(forecast_records).set_index("Date")


# 7. EXPORT — Actual + Predicted → single CSV

def export_results(model, feature_df: pd.DataFrame,
                   forecast_df: pd.DataFrame, feature_cols: list):
    """
    Populates Predicted_Sales for BOTH historical and future rows.
    Historical: model.predict() on the full feature matrix (in-sample fit).
    Future    : rolling autoregressive predictions from generate_forecast().
    """
    actual_df = feature_df[["Total_Sales"]].rename(
        columns={"Total_Sales": "Actual_Sales"})

    # ── Key fix: predict on every historical row, not just future ones ────────
    historical_preds = model.predict(feature_df[feature_cols])
    historical_preds = np.expm1(historical_preds)   # inverse of log1p
    # historical_preds = historical_preds ** 2  # inverse of sqrt transformation
    actual_df["Predicted_Sales"] = np.maximum(historical_preds, 0)

    # Future rows have no Actual_Sales
    forecast_df["Actual_Sales"] = np.nan
    combined = pd.concat([actual_df, forecast_df]).reset_index()
    combined.columns = ["Date", "Actual_Sales", "Predicted_Sales"]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    combined.to_csv(OUTPUT_FILE, index=False)
    print(f"\n[SUCCESS] Forecast exported → {OUTPUT_FILE}")
    engine = get_engine()

    db_df = combined.rename(columns={
    "Date":"date",
    "Actual_Sales":"actual_sales",
    "Predicted_Sales":"predicted_sales"
})
    
    if db_df.empty:
        raise ValueError(
        "sales_forecast dataframe is empty"
    )

    db_df.to_sql(
    "sales_forecast",
    con=engine,
    if_exists="replace",
    index=False
)

    print("[SUCCESS] Forecast written to SQL table")
    print(f"          Historical rows : {len(actual_df)}  (both columns populated)")
    print(f"          Future rows     : {len(forecast_df)}  (Predicted_Sales only)")

    _plot_forecast(combined)
    return combined


def _plot_forecast(df: pd.DataFrame):

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(pd.to_datetime(df["Date"]), df["Actual_Sales"],
            label="Actual Sales", color="#1F4E79", linewidth=1.2)
    ax.plot(pd.to_datetime(df["Date"]), df["Predicted_Sales"],
            label="Forecast (30d)", color="#C0392B", linewidth=2, linestyle="--")
    ax.set_title("Sales Forecast — Actual vs Predicted (Level 2 Features)", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue (£)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    plot_path = os.path.join(OUTPUT_DIR, "sales_forecast_plot.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[INFO] Forecast plot saved → {plot_path}")


# MAIN
FEATURES = ["DayOfWeek", "Month", "Lag_1", "Lag_7",
            "Is_Weekend", "Is_Holiday", "Lag_14", "Lag_30",
            "Rolling_7", "Trend", "Was_Zero", "Is_Spike", "Rolling_Max_7"]
TARGET   = "Total_Sales"


def main():
    print("=" * 65)
    print("  SPRINT 5 — Level 2 Forecast (RandomForest + GridSearchCV)")
    print("=" * 65)

    engine       = get_engine()
    raw_series   = load_daily_sales(engine)
    daily_series = resample_daily(raw_series)
    feature_df   = build_features(daily_series)

    X = feature_df[FEATURES]
    # y = feature_df[TARGET]
    y = np.log1p(feature_df[TARGET])  # log transformation to reduce skewness
    # y = np.sqrt(feature_df[TARGET])

    # Tune on full training set 
    non_zero_mask = y > 0
    best_model = tune_model(X, y)
    
    # Evaluate on held-out last 30 days 
    X_train, X_test = X.iloc[:-30], X.iloc[-30:]
    y_train, y_test = y.iloc[:-30], y.iloc[-30:]
    best_model.fit(X_train, y_train)

    test_preds = best_model.predict(X_test)
    y_test_actual = np.expm1(y_test)
    test_preds_actual = np.expm1(test_preds)
    mae  = mean_absolute_error(y_test_actual, test_preds_actual)
    rmse = np.sqrt(mean_squared_error(y_test_actual, test_preds_actual))
    print(f"\n[TEST METRICS] MAE: £{mae:,.2f}  |  RMSE: £{rmse:,.2f}")

    # Refit on ALL data before forecasting future 
    best_model.fit(X, y)
    plot_feature_importance(best_model, FEATURES)

    forecast_df = generate_forecast(best_model, feature_df, daily_series, FEATURES)
    export_results(best_model, feature_df, forecast_df, FEATURES)

    print("\n[DONE] Level 2 forecasting complete.\n")


if __name__ == "__main__":
    main()