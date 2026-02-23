# Customer Segmentation - Complete Architecture

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         DATA PIPELINE                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  Raw Data (CSV/API/DB)                                               │
│       ↓                                                               │
│  [Data Ingestion] → data/raw/customers.csv                           │
│       ↓                                                               │
│  [Data Cleaning]                                                      │
│   • Remove duplicates                                                 │
│   • Handle missing values                                             │
│   • Fix data types                                                    │
│   • Outlier detection (IQR)                                           │
│       ↓                                                               │
│  [Data Analysis]                                                      │
│   • Descriptive statistics                                            │
│   • Correlation analysis                                              │
│   • Group-by insights                                                 │
│       ↓                                                               │
│  [EDA - Exploratory Data Analysis]                                    │
│   • Manual plots (matplotlib/seaborn)                                 │
│   • Auto-EDA (ydata-profiling)                                        │
│   • Sweetviz reports                                                  │
│       ↓                                                               │
│  [Feature Engineering] ⭐ CRITICAL FOR CLUSTERING                     │
│   • RFM Features (Recency, Frequency, Monetary)                       │
│   • Categorical encoding (One-Hot)                                    │
│   • Feature scaling (StandardScaler) ← MUST DO                        │
│       ↓                                                               │
│  data/processed/features.csv                                          │
│                                                                       │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                      MODEL TRAINING                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  [KMeans Clustering] - Baseline                                       │
│   • n_clusters = 4                                                    │
│   • Fast, scalable                                                    │
│   • Supports predict()                                                │
│       ↓                                                               │
│  [Hierarchical Clustering] - Interpretability                         │
│   • Linkage = ward                                                    │
│   • Dendrogram visualization                                          │
│   • Better for small datasets                                         │
│       ↓                                                               │
│  [MLflow Tracking]                                                    │
│   • Log parameters                                                    │
│   • Log metrics                                                       │
│   • Log models                                                        │
│   • Log artifacts                                                     │
│       ↓                                                               │
│  models/model.pkl (KMeans for deployment)                             │
│                                                                       │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                      EVALUATION                                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  [Clustering Metrics]                                                 │
│   • Silhouette Score (higher = better, -1 to 1)                      │
│   • Davies-Bouldin Score (lower = better)                            │
│   • Calinski-Harabasz Score (higher = better)                        │
│       ↓                                                               │
│  [Visualizations]                                                     │
│   • PCA 2D cluster plots                                              │
│   • Cluster distribution                                              │
│       ↓                                                               │
│  [Cluster Analysis]                                                   │
│   • Mean/std per cluster                                              │
│   • Cluster sizes                                                     │
│   • Business interpretations                                          │
│       ↓                                                               │
│  reports/metrics.json                                                 │
│  reports/kmeans_clusters.png                                          │
│                                                                       │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                      DEPLOYMENT (MLOps)                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  [FastAPI Service]                                                    │
│   • POST /predict → single prediction                                │
│   • POST /batch_predict → bulk predictions                           │
│   • GET /health → health check                                       │
│   • Returns: cluster ID + description                                │
│       ↓                                                               │
│  [Docker Container]                                                   │
│   • Python 3.10 slim                                                  │
│   • Health checks                                                     │
│   • Volume mounts for models                                          │
│       ↓                                                               │
│  [Docker Compose]                                                     │
│   • API service (port 8000)                                           │
│   • MLflow UI (port 5000)                                             │
│       ↓                                                               │
│  Production Ready API                                                 │
│                                                                       │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                      MONITORING & DRIFT                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  [Evidently AI]                                                       │
│   • Data drift detection                                              │
│   • Data quality monitoring                                           │
│   • HTML reports                                                      │
│       ↓                                                               │
│  [Cluster Centroid Drift] ⭐ CLUSTERING-SPECIFIC                     │
│   • Compare reference vs current centroids                            │
│   • Euclidean distance calculation                                    │
│   • Alert if drift > threshold                                        │
│   • Indicates segment shift over time                                 │
│       ↓                                                               │
│  [Alerts]                                                             │
│   • Retrain trigger if drift detected                                 │
│   • Email/Slack notifications                                         │
│       ↓                                                               │
│  reports/drift/drift_report_*.html                                    │
│                                                                       │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                      FEATURE STORE (Feast)                           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  [Feature Definitions]                                                │
│   • Customer entity                                                   │
│   • Feature views (RFM, demographics)                                 │
│   • TTL = 365 days                                                    │
│       ↓                                                               │
│  [Online Store] - SQLite                                              │
│   • Low-latency feature serving                                       │
│   • Real-time predictions                                             │
│       ↓                                                               │
│  [Offline Store] - File                                               │
│   • Historical features                                               │
│   • Training data generation                                          │
│       ↓                                                               │
│  feast apply (deploy features)                                        │
│  feast materialize (sync to online store)                             │
│                                                                       │
└─────────────────────────────────────────────────────────────────────┘
```

## 📊 Data Flow

```
Kaggle/CSV → Ingest → Clean → Engineer → Train → Evaluate → Deploy
                ↓        ↓        ↓         ↓        ↓         ↓
              raw/   processed/ features/  models/  reports/  API
                                                               ↓
                                                          Predictions
                                                               ↓
                                                          Drift Check
                                                               ↓
                                                          Retrain?
```

## 🎯 Success Checklist

### ✅ Data Pipeline
- [x] Raw data ingestion from CSV/API/DB
- [x] Data cleaning (missing, duplicates, types, outliers)
- [x] Data analysis (describe, correlation, groupby)
- [x] EDA with plots
- [x] Auto-EDA reports (ydata-profiling, sweetviz)

### ✅ Feature Engineering
- [x] RFM feature creation
- [x] Categorical encoding (one-hot)
- [x] Feature scaling (StandardScaler) ⭐ CRITICAL
- [x] Feature persistence

### ✅ Model Building
- [x] KMeans baseline model
- [x] Hierarchical clustering for interpretability
- [x] Model serialization (joblib)

### ✅ Evaluation
- [x] Silhouette score
- [x] Davies-Bouldin score
- [x] Calinski-Harabasz score
- [x] Cluster visualizations (PCA)
- [x] Cluster analysis and interpretation

### ✅ MLOps - MLflow
- [x] Experiment tracking
- [x] Parameter logging
- [x] Metric logging
- [x] Model registry
- [x] Artifact storage

### ✅ MLOps - Drift Detection
- [x] Evidently integration
- [x] Data drift monitoring
- [x] Cluster centroid drift ⭐ CLUSTERING-SPECIFIC
- [x] Drift reports and alerts

### ✅ MLOps - Feature Store
- [x] Feast setup
- [x] Feature definitions
- [x] Online store (SQLite)
- [x] Offline store (File)

### ✅ Deployment
- [x] FastAPI REST API
- [x] Prediction endpoint (/predict)
- [x] Batch prediction endpoint
- [x] Health check endpoint
- [x] Cluster descriptions

### ✅ Containerization
- [x] Dockerfile
- [x] Docker Compose
- [x] Health checks
- [x] Volume mounts
- [x] MLflow service

### ✅ Project Structure
- [x] Standard template structure
- [x] Config management (YAML)
- [x] Modular code organization
- [x] Documentation (README, ARCHITECTURE)
- [x] Requirements.txt
- [x] .gitignore

## 🚀 Quick Start Commands

```bash
# 1. Setup
pip install -r requirements.txt

# 2. Run complete pipeline
python run_pipeline.py

# 3. View MLflow experiments
mlflow ui --backend-store-uri mlruns

# 4. Start API
uvicorn api.main:app --reload

# 5. Test prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"Age": 35, "Annual_Income": 50000, "Spending_Score": 60}'

# 6. Check drift
python monitoring/drift_check.py

# 7. Deploy with Docker
cd docker
docker-compose up -d

# 8. Feast feature store (optional)
cd feature_store/feature_repo
feast apply
feast materialize-incremental $(date +%Y-%m-%d)
```

## 🔑 Key Differentiators for Clustering

1. **Feature Scaling is MANDATORY** - Clustering algorithms are distance-based
2. **RFM Features** - Domain-specific features for customer segmentation
3. **Centroid Drift Detection** - Monitor if customer segments shift over time
4. **Interpretable Clusters** - Business-friendly segment descriptions
5. **Multiple Algorithms** - KMeans (speed) + Hierarchical (interpretability)

## 📈 Metrics Interpretation

- **Silhouette Score**: 0.5-0.7 = Good, >0.7 = Excellent
- **Davies-Bouldin**: <1.0 = Good, lower is better
- **Calinski-Harabasz**: Higher is better (no fixed range)

## 🎯 Business Value

Each cluster represents a customer segment:
- **Cluster 0**: Budget Conscious → Target with discounts
- **Cluster 1**: High Value → VIP treatment, premium offers
- **Cluster 2**: Potential Targets → Upsell campaigns
- **Cluster 3**: Average Customers → Standard marketing
