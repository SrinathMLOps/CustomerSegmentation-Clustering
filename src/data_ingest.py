import pandas as pd
import yaml
import os
from pathlib import Path

def load_config():
    with open('configs/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def ingest_data():
    """
    Ingest raw customer data from source
    For demo: using Mall Customers dataset
    """
    config = load_config()
    
    # Create directories
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    
    # Sample data creation (replace with actual data source)
    # In production: pd.read_csv(), API call, or DB query
    print("📥 Ingesting customer data...")
    
    # Example: Load from Kaggle or local CSV
    # df = pd.read_csv('https://raw.githubusercontent.com/...')
    
    # For now, create sample structure
    sample_data = {
        'CustomerID': range(1, 201),
        'Gender': ['Male', 'Female'] * 100,
        'Age': [25, 30, 35, 40, 45] * 40,
        'Annual_Income': [15000, 20000, 25000, 30000, 35000] * 40,
        'Spending_Score': [10, 20, 30, 40, 50] * 40
    }
    
    df = pd.DataFrame(sample_data)
    
    # Save raw data
    raw_path = config['data']['raw_path']
    df.to_csv(raw_path, index=False)
    
    print(f"✅ Data ingested: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"📁 Saved to: {raw_path}")
    
    return df

if __name__ == "__main__":
    ingest_data()
