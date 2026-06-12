"""
Enhancements: Silhouette Score to mathematically determine best K
"""

import pandas as pd
import numpy as np
import os
import warnings
import matplotlib.pyplot as plt

from sqlalchemy import text
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

#Project imports
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'database'))
from database.db_config import get_engine

warnings.filterwarnings("ignore")

# Constants 
OUTPUT_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data', 'exports')
OUTPUT_FILE  = os.path.join(OUTPUT_DIR, 'customer_segments_new.csv')
K_RANGE      = range(2, 11)          # Evaluate K from 2 to 10
RANDOM_STATE = 42


# 1. DATA PREP — Aggregate RFM metrics from the SQL database

def load_rfm_from_db(engine) -> pd.DataFrame:
    """
    Queries the raw transactions table and computes RFM metrics per customer.
    - Recency  : Days since last purchase (lower = better)
    - Frequency: Number of unique invoices
    - Monetary : Total spend (Quantity * UnitPrice)
    """
    query = text("""
        SELECT
            customer_id,
            MAX(invoice_date)                                      AS last_purchase_date,
            COUNT(DISTINCT invoice_no)                             AS frequency,
            SUM(quantity * unit_price)                             AS monetary
        FROM sales_transactions
        WHERE customer_id IS NOT NULL
          AND quantity     > 0
          AND unit_price   > 0
        GROUP BY customer_id
    """)

    with engine.connect() as conn:
        df = pd.read_sql(query, conn)

    # Recency: days from each customer's last purchase to the dataset snapshot
    # snapshot_date = pd.Timestamp("2011-12-10")   # one day after dataset end
    snapshot_date = df["last_purchase_date"].max() + pd.Timedelta(days=1)
    df["last_purchase_date"] = pd.to_datetime(df["last_purchase_date"])
    df["recency"] = (snapshot_date - df["last_purchase_date"]).dt.days

    rfm = df[["customer_id", "recency", "frequency", "monetary"]].copy()
    rfm.columns = ["CustomerID", "R", "F", "M"]
    rfm = rfm.dropna()

    print(f"[INFO] RFM dataset shape: {rfm.shape}")
    return rfm


# 2. PREPROCESSING — Scale RFM values

def scale_rfm(rfm: pd.DataFrame):
    """StandardScaler on R, F, M columns. Returns scaled array + fitted scaler."""
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm[["R", "F", "M"]])
    return rfm_scaled, scaler

def preprocess_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans RFM data:
    - Removes outliers (IQR method)
    - Applies log transform to skewed features
    """

    rfm = rfm.copy()

    # ── Remove outliers ─────────────────────────────
    for col in ["R", "F", "M"]:
        q1 = rfm[col].quantile(0.25)
        q3 = rfm[col].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        rfm = rfm[(rfm[col] >= lower) & (rfm[col] <= upper)]

    print(f"[INFO] After outlier removal: {rfm.shape}")

    # ── Log transform (fix skewness) ────────────────
    rfm["F"] = np.log1p(rfm["F"])
    rfm["M"] = np.log1p(rfm["M"])

    return rfm


# 3. MODEL SELECTION — Silhouette Score to find optimal K


def find_optimal_k(rfm_scaled: np.ndarray, k_range=K_RANGE) -> int:
    inertia_scores = []
    silhouette_scores = []
    valid_k_values = []
    best_k = None
    best_score = -1

    print("\n[INFO] Evaluating K values...")
    print(f"{'K':>4}  {'Silhouette':>12}  {'MinClusterSize':>18}")
    print("-" * 45)

    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(rfm_scaled)

        sil_score = silhouette_score(
            rfm_scaled,
            labels,
            sample_size=min(5000, len(rfm_scaled)),
            random_state=RANDOM_STATE
        )

        cluster_sizes = pd.Series(labels).value_counts()
        min_cluster_size = cluster_sizes.min()

        print(f"{k:>4}  {sil_score:>12.4f}  {min_cluster_size:>18}")

        inertia = km.inertia_
        inertia_scores.append(inertia)
        silhouette_scores.append(sil_score)

        # Reject bad clustering (tiny clusters)
        if min_cluster_size < 0.05 * len(rfm_scaled):
            continue

        if sil_score > best_score:
            best_score = sil_score
            best_k = k

    if best_k is None:
        best_k = 4
        print("\n[WARN] All K had tiny clusters. Defaulting to K=4")

    print(f"\n[RESULT] Selected K = {best_k}")
    _plot_diagnostics(list(k_range), inertia_scores, silhouette_scores)
    return best_k


def _plot_diagnostics(k_values, inertia_scores, silhouette_scores):
    """Saves Elbow + Silhouette plots to data/exports/."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Elbow
    axes[0].plot(k_values, inertia_scores, marker="o", color="#1F4E79")
    axes[0].set_title("Elbow Method — Inertia vs K", fontsize=13)
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Silhouette
    best_idx = int(np.argmax(silhouette_scores))
    axes[1].bar(k_values, silhouette_scores, color="#4BACC6", edgecolor="white")
    axes[1].bar(k_values[best_idx], silhouette_scores[best_idx],
                color="#C0392B", edgecolor="white", label=f"Best K={k_values[best_idx]}")
    axes[1].set_title("Silhouette Score vs K  (Higher = Better)", fontsize=13)
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5, axis="y")

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plot_path = os.path.join(OUTPUT_DIR, "cluster_diagnostics.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[INFO] Diagnostic plots saved → {plot_path}")


# 4. FINAL MODEL — Train with optimal K and assign labels

def train_final_model(rfm_scaled: np.ndarray, k: int) -> np.ndarray:
    """Trains final KMeans with the proven optimal K."""
    # km = KMeans(n_clusters=k, init="k-means++", n_init=15, random_state=RANDOM_STATE)
    # labels = km.fit_predict(rfm_scaled)
    # final_sil = silhouette_score(rfm_scaled, labels, sample_size=5000,
    #                              random_state=RANDOM_STATE)
    # print(f"\n[INFO] Final model — K={k}, Silhouette={final_sil:.4f}")
    # return labels

    km = KMeans(n_clusters=k, init="k-means++", n_init=15, random_state=RANDOM_STATE)
    labels = km.fit_predict(rfm_scaled)

    print("\n[DEBUG] Cluster distribution:")
    print(pd.Series(labels).value_counts())

    return labels

#CUSTOMER SEGMENT NAMES BASED ON RFM CENTROIDS (POST-CLUSTERING)

def assign_segment_names(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Assigns segments based on relative ranking of clusters
    (High / Medium / Low Value)
    """

    # Compute cluster means
    cluster_summary = rfm.groupby("Cluster_Label")[["R", "F", "M"]].mean()

    # Create a score (higher M & F, lower R is better)
    cluster_summary["Score"] = (
        -cluster_summary["R"] + cluster_summary["F"] + cluster_summary["M"]
    )

    # Rank clusters
    ranked_clusters = cluster_summary["Score"].sort_values(ascending=False)

    segment_names = ["High Value", "Medium Value", "Low Value"]

    segment_map = {}
    for i, cluster in enumerate(ranked_clusters.index):
        segment_map[cluster] = segment_names[i]

    # Map back to dataframe
    rfm["Segment"] = rfm["Cluster_Label"].map(segment_map)

    print("\n[INFO] Cluster Ranking:")
    print(cluster_summary.sort_values("Score", ascending=False))

    print("\n[INFO] Segment Mapping:")
    print(segment_map)

    return rfm





# 5. EXPORT — Save CustomerID, R, F, M, Cluster_Label

def export_segments(rfm: pd.DataFrame, labels: np.ndarray):
    rfm = rfm.copy()
    rfm["Cluster_Label"] = labels
    rfm = assign_segment_names(rfm) 

    # Human-readable segment names based on RFM cluster centroids
    cluster_summary = rfm.groupby("Cluster_Label")[["R", "F", "M"]].mean()
    print("\n[INFO] Cluster Centroids (mean RFM per cluster):")
    print(cluster_summary.round(2))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rfm.to_csv(OUTPUT_FILE, index=False)
    engine = get_engine()

    db_df = rfm.rename(columns={
    "CustomerID":"customer_id",
    "R":"r",
    "F":"f",
    "M":"m",
    "Cluster_Label":"cluster_label",
    "Segment":"segment"
})

    if db_df.empty:
        raise ValueError(
        "customer_segments dataframe is empty"
    )

    db_df.to_sql(
    "customer_segments",
    con=engine,
    if_exists="replace",
    index=False
)
    print(f"\n[SUCCESS] Segments exported → {OUTPUT_FILE}")
    print("[SUCCESS] Segments written to SQL table")
    print(f"          Shape: {rfm.shape}")
    return rfm


# MAIN

def main():
    print("=" * 60)
    print("  SPRINT 5 — Optimized Customer Segmentation (RFM + KMeans)")
    print("=" * 60)

    engine    = get_engine()
    rfm       = load_rfm_from_db(engine)
    rfm       = preprocess_rfm(rfm)  # Outlier removal + log transform
    rfm_scaled, _ = scale_rfm(rfm)

    best_k    = find_optimal_k(rfm_scaled)
    labels    = train_final_model(rfm_scaled, best_k)
    segments  = export_segments(rfm, labels)

    print("\n[INFO] Sample output:")
    print(segments.head(10).to_string(index=False))
    print("\n[DONE] Segmentation complete.\n")


if __name__ == "__main__":
    main()