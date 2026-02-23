import pandas as pd
import numpy as np
import yaml
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from pathlib import Path
import joblib

def load_config():
    with open('configs/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def create_rfm_features(df):
    """
    Create RFM (Recency, Frequency, Monetary) features
    """
    print("🔧 Creating RFM features...")
    
    # Simulate RFM if not present
    if 'Recency' not in df.columns:
        df['Recency'] = np.random.randint(1, 365, len(df))
    if 'Frequency' not in df.columns:
        df['Frequency'] = np.random.randint(1, 50, len(df))
    if 'Monetary' not in df.columns:
        df['Monetary'] = df.get('Spending_Score', np.random.randint(1, 100, len(df))) * 100
    
    return df

def encode_categorical(df, method='onehot'):
    """
    Encode categorical variables
    """
    print(f"🔧 Encoding categorical features using {method}...")
    
    categorical_cols = df.select_dtypes(include=['object']).columns
    
    if method == 'onehot':
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    return df

def scale_features(df, method='standard'):
    """
    Scale numerical features
    """
    print(f"🔧 Scaling features using {method} scaler...")
    
    # Select numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    # Choose scaler
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    elif method == 'robust':
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()
    
    # Fit and transform
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    
    # Save scaler
    Path("models").mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')
    
    return df, scaler

def engineer_features():
    """
    Complete feature engineering pipeline
    """
    config = load_config()
    
    print("⚙️ Starting feature engineering...")
    
    # Load cleaned data
    df = pd.read_csv(config['data']['processed_path'])
    
    # Store CustomerID separately
    customer_ids = df['CustomerID'] if 'CustomerID' in df.columns else None
    if customer_ids is not None:
        df = df.drop('CustomerID', axis=1)
    
    # 1. Create RFM features
    if config['features']['rfm_features']:
        df = create_rfm_features(df)
    
    # 2. Encode categorical variables
    df = encode_categorical(df, config['features']['encoding_method'])
    
    # 3. Scale features (CRITICAL for clustering)
    df, scaler = scale_features(df, config['features']['scaling_method'])
    
    # Add CustomerID back
    if customer_ids is not None:
        df.insert(0, 'CustomerID', customer_ids.values)
    
    # Save engineered features
    features_path = config['data']['features_path']
    df.to_csv(features_path, index=False)
    
    print(f"✅ Feature engineering complete: {df.shape[1]} features")
    print(f"📁 Saved to: {features_path}")
    
    return df

if __name__ == "__main__":
    engineer_features()
