# 🛍️ Customer Segmentation & Anomaly Detection
### Turning 1 Million Transactions into Actionable Customer Intelligence

---

| | |
|---|---|
| **Author** | Amr Mohammed Ali |
| **Dataset** | Online Retail II — UCI Machine Learning Repository |
| **Techniques** | RFM Engineering · PCA · K-Means · Isolation Forest · t-SNE |
| **Scale** | 1,067,371 transactions · 5,878 customers · 37 countries |
| **Result** | 4 customer personas · 294 anomalies · deployed intelligence system |
| **Kaggle** | [Notebook](https://www.kaggle.com/code/amrmohammedali/customer-segmentation-anomaly-detection) |
| **GitHub** | [Repository](https://github.com/Amr-Mo-ali) |

---

## 🏦 Business Context

An e-commerce company sends the same marketing email to all customers.
Open rate: 2%. Most customers ignore it.

**Why?** Because not all customers are the same.

A customer who bought yesterday needs a different message than one
who hasn't bought in 2 years. This project builds the system that
knows the difference — automatically, at scale, with no labels.

### Business Value

| Without Segmentation | With Segmentation |
|---|---|
| 2% email open rate | 15–25% targeted open rate |
| Budget wasted on all customers | Budget focused on at-risk only |
| VIPs treated like everyone else | Champions identified and retained |
| Anomalies discovered too late | Flagged proactively before loss |

---

## 🔬 What Makes This Different

Most ML projects predict labels someone already assigned.
This project **discovers structure nobody labeled.**

There is no "correct answer" to validate against.
The hardest part wasn't the algorithm — it was proving the clusters
were real and translating them into decisions a VP can act on
Monday morning.

---

## 📊 Dataset

- **Source:** [Online Retail II — UCI](https://archive.ics.uci.edu/ml/datasets/Online+Retail+II)
- **Period:** December 2009 – December 2010
- **Raw size:** 1,067,371 transaction lines
- **After cleaning:** 805,549 rows · 5,878 unique customers
- **Countries:** 37

| Column | Description |
|---|---|
| Invoice | Transaction ID. Prefix 'C' = cancellation |
| Quantity | Units per line. Negative = return |
| Price | Unit price in GBP (£) |
| CustomerID | Unique customer identifier |
| InvoiceDate | Transaction timestamp |
| Country | Customer country |

---

## 🛠 Project Workflow

```
1. Data Loading          → understand raw structure, identify quality issues
2. Data Cleaning         → remove cancellations, returns, missing IDs
3. RFM Engineering       → collapse 805k rows into 5,878 customer profiles
4. Feature Engineering   → ChargePerTenure, CostPerService, CancelRate
5. EDA                   → distributions, correlations, business patterns
6. Log Transform         → handle right skew in monetary features
7. Standard Scaling      → equal contribution to distance calculations
8. PCA                   → decorrelation + visualization (95% variance in 4 components)
9. Elbow + Silhouette    → find optimal k mathematically
10. K-Means Clustering   → 4 customer segments
11. Cluster Profiling    → name and describe each persona
12. Isolation Forest     → detect 294 anomalous customers
13. t-SNE Visualization  → map entire customer universe in 2D
14. Business Recommendations → actionable strategy per segment
```

---

## 🔍 Key Engineering Decisions

### Why Log Transform?
RFM data is always right-skewed — whale customers dominate.
Raw values cause K-Means to cluster around outliers rather than
typical behavior. `log1p(x)` compresses the range safely.

### Why PCA Before Clustering?
Not for dimensionality reduction (only 7 features) — but for:
1. **Decorrelation:** Frequency and Monetary are correlated. PCA creates independent components.
2. **Visualization:** 2D PCA projection reveals cluster structure before committing to k.

### Why k=4?
Elbow method suggested 7. Silhouette suggested 2.
k=4 was chosen because:
- k=2 is too simple for marketing action ("good vs bad")
- k=7 produces segments too small to justify campaigns
- k=4 gives 4 named personas each VP can brief their team on

### Why 3×IQR for Outliers?
High-value customers appear as statistical outliers.
3×IQR keeps them in the main clustering.
Isolation Forest then identifies them separately as a named group.

---

## 🏆 The 4 Customer Personas

| Segment | Customers | Recency | Frequency | Monetary | Action |
|---|---|---|---|---|---|
| 🏆 Champions | 1,600 | Lowest | Highest | Highest | Retain & reward |
| 💚 Active Loyals | 2,299 | Low | High | High | Nurture & upsell |
| 🆕 New Customers | 1,052 | Medium | Low | Medium | Onboard carefully |
| 😴 Idle Customers | 927 | Highest | Lowest | Lowest | Win-back or release |

### Key Insight
> Engineered features (ChargePerTenure, CostPerService) showed stronger
> correlation with customer behavior than raw RFM features.
> Domain knowledge + feature engineering outperforms raw data alone.

---

## 🚨 Anomaly Detection Results

**294 anomalous customers detected (5.0%)**

| Anomaly Type | Count | Business Meaning |
|---|---|---|
| Extreme Spenders | 124 | Immediate VIP treatment |
| Whales Gone Silent | 10 | Personal outreach — highest priority |
| Other | 160 | Individual investigation required |

**Why Isolation Forest over manual rules?**
Manual rules are brittle — they miss complex multi-dimensional patterns.
Isolation Forest learns what "normal" looks like across all 7 features
simultaneously and flags any customer that doesn't fit — without labels.

---

## 📈 Business Recommendations

### Immediate (This Week)
- Export Champions → assign personal account managers
- Export Whales Gone Silent → phone calls, not emails
- Flag High Cancellers → customer service investigation

### Short Term (This Month)
- New Customer onboarding sequence (days 1, 7, 30, 90)
- Active Loyals upsell campaign
- Idle Customers win-back offer — one attempt only

### Expected Impact
| Initiative | Expected Lift |
|---|---|
| Champions retention | 15–20% revenue protection |
| New Customer onboarding | 25% reduction in early churn |
| Whale Gone Silent recovery | £500k+ potential recovery |
| Idle win-back | 10–15% reactivation rate |

---

## 🛠 Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.x | Core language |
| Pandas + NumPy | Data manipulation |
| Matplotlib + Seaborn | Visualization |
| Scikit-learn | PCA, K-Means, Isolation Forest, t-SNE |
| Joblib | Artifact serialization |

---

## 📁 Project Structure

```
customer-segmentation/
│
├── customer_segmentation.ipynb   ← Full notebook with analysis
├── customer_segmentation.py      ← Clean Python script
├── customer_segments.csv         ← Labeled customer output
├── README.md                     ← This file
├── models/
│   ├── scaler.pkl
│   ├── pca.pkl
│   ├── kmeans.pkl
│   └── isolation_forest.pkl
└── data/
    └── online_retail_II.xlsx
```

---

## 🚀 How to Run

```bash
git clone https://github.com/Amr-Mo-ali/customer-segmentation.git
cd customer-segmentation

pip install pandas numpy matplotlib seaborn scikit-learn joblib openpyxl

jupyter notebook customer_segmentation.ipynb
```

---

## 🔮 Score a New Customer

```python
import joblib
import pandas as pd
import numpy as np

scaler     = joblib.load("models/scaler.pkl")
pca        = joblib.load("models/pca.pkl")
kmeans     = joblib.load("models/kmeans.pkl")
iso_forest = joblib.load("models/isolation_forest.pkl")

segment_names = {
    0: "Active Loyals",
    1: "Champions",
    2: "Idle Customers",
    3: "New Customers"
}

def score_customer(recency, frequency, monetary,
                   avg_order_value, tenure,
                   unique_prod, cancel_rate):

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

    segment    = kmeans.predict(X_pca)[0]
    is_anomaly = iso_forest.predict(X)[0] == -1

    print(f"Segment  : {segment_names[segment]}")
    print(f"Anomaly  : {'⚠️ Yes' if is_anomaly else '✅ No'}")
    return segment_names[segment], is_anomaly

# Example
score_customer(
    recency=15, frequency=24, monetary=4500,
    avg_order_value=187, tenure=365,
    unique_prod=42, cancel_rate=0.02
)
```

---

## 📚 Key Learnings

1. **Unsupervised ML is harder than supervised** — no labels means no easy validation
2. **Feature engineering beats raw features** — ChargePerTenure > raw RFM
3. **t-SNE is visualization only** — never cluster on t-SNE output
4. **The right k is a business decision** — not just a mathematical one
5. **Anomalies are often your most valuable customers** — don't remove them blindly
6. **A model nobody can explain is a model nobody will use** — always name your clusters

---

## 👤 Author

**Amr Mohammed Ali**
- 🎓 CS & AI Graduate — Beni Suef University (2024)
- 💼 ML Engineer | AI Automation Developer
- 🔗 [GitHub](https://github.com/Amr-Mo-ali)
- 📊 [Kaggle](https://www.kaggle.com/amrmohammedali)

---

## 📄 License

MIT License — free to use and modify with attribution.

---

*Built as part of a systematic ML study program following*
*Hands-On Machine Learning (Géron, 3rd ed.) — Chapters 8 & 9*
