import pandas as pd
import numpy as np
import yaml
import joblib

def load_config():
    with open('configs/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def get_cluster_description(cluster_id):
    """
    Return human-readable cluster descriptions
    """
    descriptions = {
        0: "Budget Conscious - Low income, low spending",
        1: "High Value - High income, high spending",
        2: "Potential Targets - High income, low spending",
        3: "Average Customers - Medium income, medium spending"
    }
    return descriptions.get(cluster_id, f"Cluster {cluster_id}")

def predict_segment(customer_data):
    """
    Predict customer segment for new data
    
    Args:
        customer_data: dict or DataFrame with customer features
    
    Returns:
        dict with cluster label and description
    """
    config = load_config()
    
    # Load model and scaler
    model = joblib.load(config['api']['model_path'])
    scaler = joblib.load('models/scaler.pkl')
    
    # Convert to DataFrame if dict
    if isinstance(customer_data, dict):
        df = pd.DataFrame([customer_data])
    else:
        df = customer_data
    
    # Preprocess (same as training)
    # Remove CustomerID if present
    if 'CustomerID' in df.columns:
        customer_id = df['CustomerID'].values[0]
        df = df.drop('CustomerID', axis=1)
    else:
        customer_id = None
    
    # Scale features
    X_scaled = scaler.transform(df)
    
    # Predict
    cluster = model.predict(X_scaled)[0]
    description = get_cluster_description(cluster)
    
    result = {
        'customer_id': customer_id,
        'cluster': int(cluster),
        'segment_description': description
    }
    
    return result

if __name__ == "__main__":
    # Example prediction
    sample_customer = {
        'Age': 35,
        'Annual_Income': 50000,
        'Spending_Score': 60,
        'Recency': 30,
        'Frequency': 15,
        'Monetary': 5000
    }
    
    result = predict_segment(sample_customer)
    print("🎯 Prediction Result:")
    print(f"  Cluster: {result['cluster']}")
    print(f"  Segment: {result['segment_description']}")
