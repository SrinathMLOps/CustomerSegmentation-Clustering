import pandas as pd
import numpy as np
import yaml
import json
import mlflow
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib

def load_config():
    with open('configs/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def calculate_metrics(X, labels):
    """
    Calculate clustering evaluation metrics
    """
    metrics = {}
    
    # Silhouette Score (higher is better, range: -1 to 1)
    metrics['silhouette_score'] = silhouette_score(X, labels)
    
    # Davies-Bouldin Score (lower is better)
    metrics['davies_bouldin_score'] = davies_bouldin_score(X, labels)
    
    # Calinski-Harabasz Score (higher is better)
    metrics['calinski_harabasz_score'] = calinski_harabasz_score(X, labels)
    
    return metrics

def plot_clusters(X, labels, model_name):
    """
    Visualize clusters (2D projection)
    """
    from sklearn.decomposition import PCA
    
    # Reduce to 2D for visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='viridis', alpha=0.6)
    plt.colorbar(scatter, label='Cluster')
    plt.title(f'{model_name} - Customer Segments (PCA)')
    plt.xlabel('First Principal Component')
    plt.ylabel('Second Principal Component')
    plt.tight_layout()
    plt.savefig(f'reports/{model_name.lower()}_clusters.png')
    plt.close()

def analyze_clusters(df, cluster_col):
    """
    Analyze cluster characteristics
    """
    print(f"\n📊 Cluster Analysis for {cluster_col}:")
    print("=" * 60)
    
    cluster_summary = df.groupby(cluster_col).agg({
        col: ['mean', 'std', 'count'] 
        for col in df.select_dtypes(include=[np.number]).columns 
        if col != cluster_col
    })
    
    print(cluster_summary)
    
    return cluster_summary

def evaluate_models():
    """
    Evaluate clustering models
    """
    config = load_config()
    
    print("📈 Starting model evaluation...")
    
    # Load data and predictions
    df = pd.read_csv('data/processed/clustered_customers.csv')
    
    # Separate features
    feature_cols = [col for col in df.columns 
                   if col not in ['CustomerID', 'KMeans_Cluster', 'Hierarchical_Cluster']]
    X = df[feature_cols]
    
    # Setup MLflow
    mlflow.set_tracking_uri(config['mlflow']['tracking_uri'])
    mlflow.set_experiment(config['mlflow']['experiment_name'])
    
    all_metrics = {}
    
    # Evaluate KMeans
    print("\n🔍 Evaluating KMeans...")
    kmeans_metrics = calculate_metrics(X, df['KMeans_Cluster'])
    all_metrics['KMeans'] = kmeans_metrics
    
    with mlflow.start_run(run_name="kmeans_evaluation"):
        mlflow.log_metrics(kmeans_metrics)
        plot_clusters(X, df['KMeans_Cluster'], 'KMeans')
        mlflow.log_artifact('reports/kmeans_clusters.png')
    
    print(f"  Silhouette Score: {kmeans_metrics['silhouette_score']:.4f}")
    print(f"  Davies-Bouldin Score: {kmeans_metrics['davies_bouldin_score']:.4f}")
    print(f"  Calinski-Harabasz Score: {kmeans_metrics['calinski_harabasz_score']:.2f}")
    
    # Evaluate Hierarchical
    print("\n🔍 Evaluating Hierarchical...")
    hier_metrics = calculate_metrics(X, df['Hierarchical_Cluster'])
    all_metrics['Hierarchical'] = hier_metrics
    
    with mlflow.start_run(run_name="hierarchical_evaluation"):
        mlflow.log_metrics(hier_metrics)
        plot_clusters(X, df['Hierarchical_Cluster'], 'Hierarchical')
        mlflow.log_artifact('reports/hierarchical_clusters.png')
    
    print(f"  Silhouette Score: {hier_metrics['silhouette_score']:.4f}")
    print(f"  Davies-Bouldin Score: {hier_metrics['davies_bouldin_score']:.4f}")
    print(f"  Calinski-Harabasz Score: {hier_metrics['calinski_harabasz_score']:.2f}")
    
    # Cluster analysis
    analyze_clusters(df, 'KMeans_Cluster')
    analyze_clusters(df, 'Hierarchical_Cluster')
    
    # Save metrics
    Path("reports").mkdir(parents=True, exist_ok=True)
    with open('reports/metrics.json', 'w') as f:
        json.dump(all_metrics, f, indent=4)
    
    print("\n✅ Evaluation complete!")
    print("📁 Metrics saved to: reports/metrics.json")
    print("📊 Visualizations saved to: reports/")
    
    return all_metrics

if __name__ == "__main__":
    evaluate_models()
