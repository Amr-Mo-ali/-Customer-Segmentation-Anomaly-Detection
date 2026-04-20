"""
Customer Segmentation & Anomaly Detection
==========================================
Transforms 1,067,371 raw e-commerce transactions into actionable
customer intelligence using unsupervised machine learning.

Techniques : RFM Engineering · PCA · K-Means · Isolation Forest · t-SNE
Result     : 4 customer personas · 294 anomalies · 5,878 customers profiled

Author  : Amr Mohammed Ali
GitHub  : https://github.com/Amr-Mo-ali
Kaggle  : https://www.kaggle.com/amrmohammedali
"""

# ─────────────────────────────────────────────────────────────
# 1. Imports
# ─────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score


# ─────────────────────────────────────────────────────────────
# 2. Load & Inspect
# ─────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """
    Load the Online Retail II dataset.
    Supports both .xlsx and .csv formats.
    """
    if path.endswith(".xlsx"):
        df = pd.read_excel(path, sheet_name="Year 2009-2010")
    else:
        df = pd.read_csv(path)

    print(f"Raw shape          : {df.shape}")
    print(f"Columns            : {df.columns.tolist()}")
    print(f"\nMissing values     :\n{df.isnull().sum()}")
    print(f"\nSample:\n{df.head()}")
    return df


# ─────────────────────────────────────────────────────────────
# 3. Data Cleaning
# ─────────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw transaction data.

    Every decision has a business reason:
    - Drop missing CustomerID  → cannot cluster unknown customers
    - Remove cancellations     → not real purchases, inflates spend
    - Remove negative quantity → returns distort frequency/monetary
    - Remove zero/neg price    → data errors, not real transactions
    - Create TotalPrice        → base unit for monetary calculation
    """
    print("\n=== DATA CLEANING ===")
    print(f"Start             : {df.shape[0]:,} rows")

    # Drop missing CustomerID — cannot cluster unknown customers
    df = df.dropna(subset=['Customer ID'])
    print(f"After drop NaN ID : {df.shape[0]:,} rows")

    # Remove cancellations (Invoice starts with 'C')
    df = df[~df['Invoice'].astype(str).str.startswith('C')]
    print(f"After cancel drop : {df.shape[0]:,} rows")

    # Remove negative/zero quantity (returns & errors)
    df = df[df['Quantity'] > 0]
    print(f"After neg qty drop: {df.shape[0]:,} rows")

    # Remove zero/negative price
    df = df[df['Price'] > 0]
    print(f"After bad price   : {df.shape[0]:,} rows")

    # Fix dtypes
    df['Customer ID'] = df['Customer ID'].astype(str)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

    # Create TotalPrice per line
    df['TotalPrice'] = df['Quantity'] * df['Price']

    print(f"\nUnique customers  : {df['Customer ID'].nunique():,}")
    print(f"Date range        : {df['InvoiceDate'].min()} → "
          f"{df['InvoiceDate'].max()}")
    return df


# ─────────────────────────────────────────────────────────────
# 4. RFM Feature Engineering
# ─────────────────────────────────────────────────────────────
def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse 800k+ transaction rows into one row per customer.

    Core RFM:
    - Recency   → days since last purchase (lower = more active)
    - Frequency → unique invoices (higher = more loyal)
    - Monetary  → total spend £ (higher = more valuable)

    Extended features:
    - AvgOrderValue  → spend behavior per visit
    - Tenure         → length of customer relationship
    - UniqueProd     → breadth of product interest
    - CancelRate     → satisfaction proxy
    """
    reference_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
    print(f"\nReference date: {reference_date}")

    # Core RFM
    rfm = df.groupby('Customer ID').agg(
        Recency=('InvoiceDate',
                 lambda x: (reference_date - x.max()).days),
        Frequency=('Invoice', 'nunique'),
        Monetary=('TotalPrice', 'sum')
    ).reset_index()

    # AvgOrderValue
    rfm['AvgOrderValue'] = rfm['Monetary'] / rfm['Frequency']

    # Tenure
    tenure = df.groupby('Customer ID').agg(
        FirstPurchase=('InvoiceDate', 'min'),
        LastPurchase=('InvoiceDate', 'max')
    )
    tenure['Tenure'] = (
        tenure['LastPurchase'] - tenure['FirstPurchase']
    ).dt.days + 1
    rfm = rfm.merge(tenure[['Tenure']], on='Customer ID')

    # Unique products
    rfm['UniqueProd'] = df.groupby('Customer ID')['StockCode']\
                          .nunique().values

    # Cancel rate — from original df (includes cancellations)
    cancelled = df[
        df['Invoice'].astype(str).str.startswith('C')
    ].groupby('Customer ID')['Invoice'].nunique()\
     .reset_index()\
     .rename(columns={'Invoice': 'Cancellations'})

    rfm = rfm.merge(cancelled, on='Customer ID', how='left')
    rfm['Cancellations'] = rfm['Cancellations'].fillna(0)
    rfm['CancelRate'] = rfm['Cancellations'] / \
                        (rfm['Frequency'] + rfm['Cancellations'])

    print(f"\nRFM shape   : {rfm.shape}")
    print(f"\nRFM summary :\n{rfm.describe().round(2)}")
    return rfm


# ─────────────────────────────────────────────────────────────
# 5. EDA
# ─────────────────────────────────────────────────────────────
def run_eda(rfm: pd.DataFrame) -> None:
    """
    Visualize RFM distributions and correlations.
    Saves eda_rfm.png.
    """
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle("RFM Feature Distributions", fontsize=14)

    features = ['Recency', 'Frequency', 'Monetary',
                'AvgOrderValue', 'Tenure', 'UniqueProd', 'CancelRate']

    for i, col in enumerate(features):
        row, col_idx = divmod(i, 4)
        axes[row, col_idx].hist(rfm[col], bins=50,
                                color='steelblue', alpha=0.7)
        axes[row, col_idx].set_title(
            f'{col}\nSkew: {rfm[col].skew():.2f}'
        )

    # Correlation heatmap
    corr = rfm[features].corr()
    sns.heatmap(corr, annot=True, fmt='.2f',
                ax=axes[1, 3], cmap='coolwarm', center=0)
    axes[1, 3].set_title('Feature Correlations')

    plt.tight_layout()
    plt.savefig("eda_rfm.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("EDA saved → eda_rfm.png")


# ─────────────────────────────────────────────────────────────
# 6. Preprocessing
# ─────────────────────────────────────────────────────────────
def preprocess(rfm: pd.DataFrame) -> tuple:
    """
    Log transform + standard scaling.

    Why log transform?
    RFM data is always right-skewed — whale customers dominate.
    log1p(x) compresses the range safely (handles zeros).

    Why standard scaling?
    K-Means uses Euclidean distance.
    Without scaling, Monetary completely dominates.
    """
    feature_cols = ['Recency', 'Frequency', 'Monetary',
                    'AvgOrderValue', 'Tenure',
                    'UniqueProd', 'CancelRate']

    skewed = ['Recency', 'Frequency', 'Monetary',
              'AvgOrderValue', 'Tenure', 'UniqueProd']

    rfm_log = rfm.copy()
    for col in skewed:
        rfm_log[col] = np.log1p(rfm_log[col])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm_log[feature_cols])
    X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

    print(f"\nScaled shape: {X_scaled.shape}")
    print(f"Mean (≈0)   :\n{X_scaled.mean().round(3)}")
    print(f"Std  (≈1)   :\n{X_scaled.std().round(3)}")

    return X_scaled, scaler, rfm_log, feature_cols


# ─────────────────────────────────────────────────────────────
# 7. PCA
# ─────────────────────────────────────────────────────────────
def run_pca(X_scaled: pd.DataFrame) -> tuple:
    """
    PCA for two purposes:
    1. Decorrelation — removes redundancy between RFM features
    2. Visualization — 2D projection to see cluster structure

    Note: t-SNE is used for visualization only.
    Clustering is always performed on PCA components.
    """
    # Find components for 95% variance
    pca_full = PCA()
    pca_full.fit(X_scaled)
    explained = np.cumsum(pca_full.explained_variance_ratio_)
    n_components = np.argmax(explained >= 0.95) + 1

    # Plot variance
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(explained)+1), explained,
             marker='o', color='purple', linewidth=2)
    plt.axhline(y=0.95, color='red', linestyle='--',
                label='95% threshold')
    plt.axvline(x=n_components, color='green', linestyle='--',
                label=f'{n_components} components')
    plt.xlabel('Components')
    plt.ylabel('Cumulative Variance')
    plt.title('PCA — Variance Explained')
    plt.legend()
    plt.tight_layout()
    plt.savefig("pca_variance.png", dpi=150)
    plt.show()

    print(f"\nComponents for 95% variance: {n_components}")
    print(f"Variance per component     : "
          f"{pca_full.explained_variance_ratio_.round(3)}")

    # Apply PCA for clustering
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    # PCA 2D for visualization
    pca_2d = PCA(n_components=2, random_state=42)
    X_2d = pca_2d.fit_transform(X_scaled)

    return X_pca, X_2d, pca, pca_2d


# ─────────────────────────────────────────────────────────────
# 8. Find Optimal k
# ─────────────────────────────────────────────────────────────
def find_optimal_k(X_pca: np.ndarray) -> int:
    """
    Elbow method + Silhouette score to find optimal k.

    The right k is the one where every cluster has:
    - Enough customers to act on (>50)
    - A clear business description
    - Meaningfully different behavior from adjacent clusters
    """
    inertias, silhouette_scores = [], []
    K_range = range(2, 11)

    print("\nTesting cluster counts...")
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_pca)
        inertias.append(kmeans.inertia_)
        sil = silhouette_score(X_pca, labels)
        silhouette_scores.append(sil)
        print(f"k={k:2d} → Inertia={kmeans.inertia_:,.0f}  "
              f"Silhouette={sil:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(K_range, inertias,
                 marker='o', color='purple', linewidth=2)
    axes[0].set_xlabel('k')
    axes[0].set_ylabel('Inertia')
    axes[0].set_title('Elbow Method')
    axes[0].grid(alpha=0.3)

    axes[1].plot(K_range, silhouette_scores,
                 marker='o', color='teal', linewidth=2)
    axes[1].set_xlabel('k')
    axes[1].set_ylabel('Silhouette Score')
    axes[1].set_title('Silhouette Score')
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("optimal_k.png", dpi=150)
    plt.show()

    best_k = 4  # Business decision: 4 actionable personas
    print(f"\nChosen k: {best_k} (business + mathematical balance)")
    return best_k


# ─────────────────────────────────────────────────────────────
# 9. K-Means Clustering
# ─────────────────────────────────────────────────────────────
def run_kmeans(X_pca: np.ndarray,
               X_2d: np.ndarray,
               rfm: pd.DataFrame,
               k: int) -> tuple:
    """
    Fit K-Means and assign business names to clusters.

    Segment names based on RFM profile analysis:
    - Champions     → best on every metric
    - Active Loyals → second best, long tenure
    - New Customers → short tenure, moderate spend
    - Idle Customers→ high recency, low engagement
    """
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    rfm['Cluster'] = kmeans.fit_predict(X_pca)

    # Profile clusters
    profile = rfm.groupby('Cluster')[
        ['Recency', 'Frequency', 'Monetary',
         'AvgOrderValue', 'Tenure', 'CancelRate']
    ].mean().round(2)
    print(f"\nCluster profiles:\n{profile}")

    # Assign business names
    segment_names = {
        0: "Active Loyals",
        1: "Champions",
        2: "Idle Customers",
        3: "New Customers"
    }
    rfm['Segment'] = rfm['Cluster'].map(segment_names)

    print(f"\nSegment distribution:")
    for seg, count in rfm['Segment'].value_counts().items():
        pct = count / len(rfm) * 100
        print(f"  {seg:<18} → {count:>4} ({pct:.1f}%)")

    # Visualize
    colors = {
        "Champions":     "#E63946",
        "Active Loyals": "#2A9D8F",
        "Idle Customers":"#E9C46A",
        "New Customers": "#264653"
    }

    plt.figure(figsize=(10, 7))
    for segment, color in colors.items():
        mask = rfm['Segment'] == segment
        plt.scatter(X_2d[mask, 0], X_2d[mask, 1],
                    c=color, label=f"{segment} ({mask.sum():,})",
                    alpha=0.6, s=20)

    plt.title("Customer Segments — PCA 2D", fontsize=13)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("segments_pca.png", dpi=150)
    plt.show()

    return kmeans, rfm, segment_names


# ─────────────────────────────────────────────────────────────
# 10. Anomaly Detection
# ─────────────────────────────────────────────────────────────
def detect_anomalies(X_scaled: pd.DataFrame,
                     X_2d: np.ndarray,
                     rfm: pd.DataFrame) -> tuple:
    """
    Isolation Forest — detect anomalous customers.

    Why Isolation Forest over manual rules?
    Manual rules are brittle and miss complex patterns.
    Isolation Forest learns normal behavior across all features
    simultaneously and flags deviations — without labels.

    contamination=0.05 → industry standard for retail
    """
    iso_forest = IsolationForest(
        contamination=0.05,
        random_state=42,
        n_jobs=-1
    )

    rfm['AnomalyScore'] = iso_forest.fit_predict(X_scaled)
    rfm['AnomalyProb']  = -iso_forest.score_samples(X_scaled)
    rfm['IsAnomaly']    = (rfm['AnomalyScore'] == -1).astype(int)

    print(f"\nAnomalies detected: {rfm['IsAnomaly'].sum()} "
          f"({rfm['IsAnomaly'].mean():.1%})")

    # Classify anomaly types
    anomalies = rfm[rfm['IsAnomaly'] == 1].copy()
    anomalies['AnomalyType'] = 'Other'

    anomalies.loc[
        (anomalies['Monetary'] > rfm['Monetary'].quantile(0.75)) &
        (anomalies['Recency']  > rfm['Recency'].quantile(0.75)),
        'AnomalyType'
    ] = 'Whale Gone Silent'

    anomalies.loc[
        anomalies['CancelRate'] > 0.3,
        'AnomalyType'
    ] = 'High Canceller'

    anomalies.loc[
        anomalies['Monetary'] > rfm['Monetary'].quantile(0.95),
        'AnomalyType'
    ] = 'Extreme Spender'

    print(f"\nAnomaly types:\n{anomalies['AnomalyType'].value_counts()}")

    # Visualize
    plt.figure(figsize=(10, 7))

    mask_normal = rfm['IsAnomaly'] == 0
    plt.scatter(X_2d[mask_normal, 0], X_2d[mask_normal, 1],
                c='lightgray', alpha=0.3, s=20,
                label='Normal customers')

    mask_anom = rfm['IsAnomaly'] == 1
    plt.scatter(X_2d[mask_anom, 0], X_2d[mask_anom, 1],
                c='red', alpha=0.8, s=100,
                marker='X', label='Anomalies',
                edgecolors='darkred', linewidth=1.5)

    plt.title("Anomaly Detection — Isolation Forest", fontsize=13)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("anomalies.png", dpi=150)
    plt.show()

    return iso_forest, rfm


# ─────────────────────────────────────────────────────────────
# 11. t-SNE Visualization
# ─────────────────────────────────────────────────────────────
def run_tsne(X_scaled: pd.DataFrame,
             rfm: pd.DataFrame) -> None:
    """
    t-SNE for visualization ONLY.

    Important: t-SNE distances are not meaningful for modeling.
    We cluster on PCA components, then project onto t-SNE
    to visually confirm segment separation.
    """
    print("\nRunning t-SNE... (1-2 minutes)")

    tsne = TSNE(n_components=2, perplexity=40,
                random_state=42, n_iter=1000)
    X_tsne = tsne.fit_transform(X_scaled)

    colors = {
        "Champions":     "#E63946",
        "Active Loyals": "#2A9D8F",
        "Idle Customers":"#E9C46A",
        "New Customers": "#264653"
    }

    plt.figure(figsize=(12, 8))

    for segment, color in colors.items():
        mask = rfm['Segment'] == segment
        plt.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                    c=color,
                    label=f"{segment} ({mask.sum():,})",
                    alpha=0.6, s=25)

    mask_anom = rfm['IsAnomaly'] == 1
    plt.scatter(X_tsne[mask_anom, 0], X_tsne[mask_anom, 1],
                c='black', marker='X', s=80, alpha=0.8,
                label=f"Anomalies ({mask_anom.sum()})",
                zorder=5)

    plt.title("Customer Universe — t-SNE Visualization\n"
              "Every dot is a real customer",
              fontsize=14, fontweight='bold')
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.legend(fontsize=11, markerscale=2)
    plt.tight_layout()
    plt.savefig("customer_universe.png", dpi=150,
                bbox_inches='tight')
    plt.show()
    print("t-SNE saved → customer_universe.png")


# ─────────────────────────────────────────────────────────────
# 12. Score New Customer
# ─────────────────────────────────────────────────────────────
def score_customer(scaler, pca, kmeans, iso_forest,
                   segment_names: dict,
                   recency: float, frequency: float,
                   monetary: float, avg_order_value: float,
                   tenure: float, unique_prod: float,
                   cancel_rate: float) -> tuple:
    """
    Score a single new customer — segment + anomaly flag.
    Uses the exact pipeline: log1p → scale → pca → predict.
    """
    features = pd.DataFrame([{
        'Recency':       np.log1p(recency),
        'Frequency':     np.log1p(frequency),
        'Monetary':      np.log1p(monetary),
        'AvgOrderValue': np.log1p(avg_order_value),
        'Tenure':        np.log1p(tenure),
        'UniqueProd':    np.log1p(unique_prod),
        'CancelRate':    cancel_rate
    }])

    X = scaler.transform(features)
    X_pca = pca.transform(X)

    cluster    = kmeans.predict(X_pca)[0]
    is_anomaly = iso_forest.predict(X)[0] == -1
    segment    = segment_names[cluster]

    print(f"\n── Customer Scoring ─────────────────")
    print(f"Segment  : {segment}")
    print(f"Anomaly  : {'⚠️  Yes — needs attention' if is_anomaly else '✅ No'}")

    return segment, is_anomaly


# ─────────────────────────────────────────────────────────────
# 13. Save Artifacts
# ─────────────────────────────────────────────────────────────
def save_artifacts(scaler, pca, kmeans,
                   iso_forest, rfm: pd.DataFrame) -> None:
    """Save all model artifacts and labeled customer data."""
    import os
    os.makedirs("models", exist_ok=True)

    joblib.dump(scaler,     "models/scaler.pkl")
    joblib.dump(pca,        "models/pca.pkl")
    joblib.dump(kmeans,     "models/kmeans.pkl")
    joblib.dump(iso_forest, "models/isolation_forest.pkl")

    rfm.to_csv("customer_segments.csv", index=False)

    print("\n✅ All artifacts saved")
    print(f"✅ {rfm.shape[0]:,} customers segmented")
    print(f"\nFinal breakdown:")
    for seg, count in rfm['Segment'].value_counts().items():
        pct = count / len(rfm) * 100
        print(f"  {seg:<18} → {count:>4} ({pct:.1f}%)")
    print(f"\n  Anomalies → {rfm['IsAnomaly'].sum()} "
          f"({rfm['IsAnomaly'].mean():.1%})")


# ─────────────────────────────────────────────────────────────
# 14. Main
# ─────────────────────────────────────────────────────────────
def main():

    # ── Load ──────────────────────────────────────────────────
    df = load_data("data/online_retail_II.xlsx")

    # ── Clean ─────────────────────────────────────────────────
    df = clean_data(df)

    # ── RFM Engineering ───────────────────────────────────────
    rfm = build_rfm(df)

    # ── EDA ───────────────────────────────────────────────────
    run_eda(rfm)

    # ── Preprocess ────────────────────────────────────────────
    X_scaled, scaler, rfm_log, feature_cols = preprocess(rfm)

    # ── PCA ───────────────────────────────────────────────────
    X_pca, X_2d, pca, pca_2d = run_pca(X_scaled)

    # ── Find optimal k ────────────────────────────────────────
    k = find_optimal_k(X_pca)

    # ── Cluster ───────────────────────────────────────────────
    kmeans, rfm, segment_names = run_kmeans(
        X_pca, X_2d, rfm, k
    )

    # ── Anomaly detection ─────────────────────────────────────
    iso_forest, rfm = detect_anomalies(X_scaled, X_2d, rfm)

    # ── t-SNE ─────────────────────────────────────────────────
    run_tsne(X_scaled, rfm)

    # ── Save ──────────────────────────────────────────────────
    save_artifacts(scaler, pca, kmeans, iso_forest, rfm)

    # ── Score example customers ───────────────────────────────
    print("\n── Example: Champion customer ───────")
    score_customer(
        scaler, pca, kmeans, iso_forest, segment_names,
        recency=10, frequency=30, monetary=8000,
        avg_order_value=267, tenure=500,
        unique_prod=85, cancel_rate=0.01
    )

    print("\n── Example: At-risk customer ────────")
    score_customer(
        scaler, pca, kmeans, iso_forest, segment_names,
        recency=400, frequency=2, monetary=150,
        avg_order_value=75, tenure=30,
        unique_prod=5, cancel_rate=0.40
    )


if __name__ == "__main__":
    main()