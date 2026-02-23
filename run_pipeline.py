"""
Complete ML Pipeline Runner
Executes all steps from data ingestion to evaluation
"""
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.data_ingest import ingest_data
from src.data_cleaning import clean_data
from src.feature_engineering import engineer_features
from src.train import train_models
from src.evaluate import evaluate_models

def run_pipeline():
    """
    Execute complete ML pipeline
    """
    print("=" * 70)
    print("🚀 CUSTOMER SEGMENTATION PIPELINE")
    print("=" * 70)
    
    try:
        # Step 1: Data Ingestion
        print("\n[1/5] Data Ingestion")
        print("-" * 70)
        ingest_data()
        
        # Step 2: Data Cleaning
        print("\n[2/5] Data Cleaning")
        print("-" * 70)
        clean_data()
        
        # Step 3: Feature Engineering
        print("\n[3/5] Feature Engineering")
        print("-" * 70)
        engineer_features()
        
        # Step 4: Model Training
        print("\n[4/5] Model Training")
        print("-" * 70)
        train_models()
        
        # Step 5: Model Evaluation
        print("\n[5/5] Model Evaluation")
        print("-" * 70)
        evaluate_models()
        
        print("\n" + "=" * 70)
        print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print("\n📊 Next Steps:")
        print("  1. View MLflow UI: mlflow ui --backend-store-uri mlruns")
        print("  2. Check EDA report: reports/eda_report.html")
        print("  3. Start API: uvicorn api.main:app --reload")
        print("  4. Check drift: python monitoring/drift_check.py")
        print("  5. Docker deploy: cd docker && docker-compose up")
        
    except Exception as e:
        print(f"\n❌ Pipeline failed: {str(e)}")
        raise

if __name__ == "__main__":
    run_pipeline()
