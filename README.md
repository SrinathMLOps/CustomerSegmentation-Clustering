# Customer Segmentation (Clustering) Project

## Project Overview
End-to-end ML pipeline for customer segmentation using clustering algorithms with complete MLOps integration.

## Architecture

```
Raw Data → Cleaning → Analysis → EDA → Feature Engineering → Model → Evaluation → Deployment
    ↓          ↓         ↓        ↓            ↓              ↓          ↓            ↓
  CSV/DB   Missing   Stats   Auto-EDA      RFM Scale      KMeans    Silhouette   FastAPI
                    Corr              Encoding         Hierarchical  Davies      Docker
                                                                                  MLflow
                                                                                  Drift
                                                                                  Feast
```

## Features
- **Data Pipeline**: Automated ingestion, cleaning, and preprocessing
- **Feature Engineering**: RFM analysis, scaling, encoding
- **Models**: KMeans (baseline), Hierarchical Clustering
- **Auto-EDA**: Automated exploratory data analysis reports
- **MLflow**: Experiment tracking and model registry
- **Drift Detection**: Monitor cluster centroid shifts
- **Feature Store**: Feast integration for feature management
- **API**: FastAPI endpoint for real-time predictions
- **Containerization**: Docker deployment

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run pipeline
python src/data_ingest.py
python src/data_cleaning.py
python src/feature_engineering.py
python src/train.py
python src/evaluate.py

# Start API
uvicorn api.main:app --reload

# Check drift
python monitoring/drift_check.py
```

## Project Structure
See folder tree below for complete organization.
