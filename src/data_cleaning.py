import pandas as pd
import yaml
import numpy as np
from pathlib import Path

def load_config():
    with open('configs/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def clean_data():
    """
    Clean raw data: handle missing values, duplicates, outliers, types
    """
    config = load_config()
    
    print("🧹 Starting data cleaning...")
    
    # Load raw data
    df = pd.read_csv(config['data']['raw_path'])
    print(f"Initial shape: {df.shape}")
    
    # 1. Remove duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    print(f"Duplicates removed: {initial_rows - len(df)}")
    
    # 2. Handle missing values
    missing_before = df.isnull().sum().sum()
    df = df.dropna()  # or df.fillna() based on strategy
    print(f"Missing values handled: {missing_before}")
    
    # 3. Fix data types
    if 'CustomerID' in df.columns:
        df['CustomerID'] = df['CustomerID'].astype(str)
    
    # 4. Handle outliers (IQR method)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        if outliers > 0:
            print(f"Outliers in {col}: {outliers}")
        # Optional: df = df[(df[col] >= lower) & (df[col] <= upper)]
    
    # 5. Save cleaned data
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    processed_path = config['data']['processed_path']
    df.to_csv(processed_path, index=False)
    
    print(f"✅ Data cleaned: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"📁 Saved to: {processed_path}")
    
    return df

if __name__ == "__main__":
    clean_data()
