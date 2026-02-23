import pandas as pd
import numpy as np
import yaml
import mlflow
import mlflow.sklearn
from sklearn.cluster import KMeans, AgglomerativeClustering
from pathlib import Path
import joblib

def load_config():
    with open('configs/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def train_kmeans(X, config):
    """
    Train KMeans clustering model (baseline)
    """
    print("🤖 Training KMeans model...")
    
    model = KMeans(
        n_clusters=config['model']['kmeans']['n_clusters'],
        random_state=config['model']['kmeans']['random_state'],
        max_iter=config['model']['kmeans']['max_iter']
    )
    
    clusters = model.fit_predict(X)
    
    return model, clusters

def train_hierarchical(X, config):
    """
    Train Hierarchical clustering for interpretability
    """
    print("🤖 Training Hierarchical clustering model...")
    
    model = AgglomerativeClustering(
        n_clusters=config['model']['hierarchical']['n_clusters'],
        linkage=config['model']['hierarchical']['linkage']
    )
    
    clusters = model.fit_predict(X)
    
    return model, clusters

def train_models():
    """
    Train clustering models with MLflow tracking
    """
    config = load_config()
    
    # Setup MLflow
    mlflow.set_tracking_uri(config['mlflow']['tracking_uri'])
    mlflow.set_experiment(config['mlflow']['experiment_name'])
    
    print("🚀 Starting model training...")
    
    # Load features
    df = pd.read_csv(config['data']['features_path'])
    
    # Separate CustomerID if present
    if 'CustomerID' in df.columns:
        customer_ids = df['CustomerID']
        X = df.drop('CustomerID', axis=1)
    else:
        customer_ids = None
        X = df
    
    # Create models directory
    Path("models").mkdir(parents=True, exist_ok=True)
    
    # Train KMeans with MLflow
    with mlflow.start_run(run_name="kmeans_baseline"):
        kmeans_model, kmeans_clusters = train_kmeans(X, config)
        
        # Log parameters
        mlflow.log_params(config['model']['kmeans'])
        
        # Log model
        mlflow.sklearn.log_model(kmeans_model, "model")
        
        # Save locally
        joblib.dump(kmeans_model, 'models/kmeans_model.pkl')
        
        print(f"✅ KMeans trained: {config['model']['kmeans']['n_clusters']} clusters")
    
    # Train Hierarchical with MLflow
    with mlflow.start_run(run_name="hierarchical"):
        hier_model, hier_clusters = train_hierarchical(X, config)
        
        # Log parameters
        mlflow.log_params(config['model']['hierarchical'])
        
        # Save locally (Hierarchical doesn't support predict on new data)
        joblib.dump(hier_model, 'models/hierarchical_model.pkl')
        
        print(f"✅ Hierarchical trained: {config['model']['hierarchical']['n_clusters']} clusters")
    
    # Save predictions
    results_df = df.copy()
    if customer_ids is not None:
        results_df['CustomerID'] = customer_ids
    results_df['KMeans_Cluster'] = kmeans_clusters
    results_df['Hierarchical_Cluster'] = hier_clusters
    
    results_df.to_csv('data/processed/clustered_customers.csv', index=False)
    
    # Save best model (KMeans for deployment)
    joblib.dump(kmeans_model, config['api']['model_path'])
    
    print("✅ Training complete! Models saved.")
    print(f"📊 MLflow UI: mlflow ui --backend-store-uri {config['mlflow']['tracking_uri']}")
    
    return kmeans_model, hier_model

if __name__ == "__main__":
    train_models()
