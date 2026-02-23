import pandas as pd
import numpy as np
import yaml
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.metrics import DatasetDriftMetric
import joblib
from pathlib import Path
from datetime import datetime

def load_config():
    with open('configs/config.yaml', 'r') as f:
        return yaml.safe_load(f)

def calculate_centroid_drift(reference_centroids, current_centroids, threshold=0.1):
    """
    Calculate drift in cluster centroids
    
    Cluster centroids shifting over time indicates segment drift
    """
    print("🔍 Checking cluster centroid drift...")
    
    # Calculate Euclidean distance between centroids
    distances = []
    for ref, curr in zip(reference_centroids, current_centroids):
        dist = np.linalg.norm(ref - curr)
        distances.append(dist)
    
    avg_drift = np.mean(distances)
    max_drift = np.max(distances)
    
    drift_detected = avg_drift > threshold
    
    print(f"  Average centroid drift: {avg_drift:.4f}")
    print(f"  Maximum centroid drift: {max_drift:.4f}")
    print(f"  Threshold: {threshold}")
    print(f"  Drift detected: {'⚠️ YES' if drift_detected else '✅ NO'}")
    
    return {
        'avg_drift': avg_drift,
        'max_drift': max_drift,
        'threshold': threshold,
        'drift_detected': drift_detected,
        'centroid_distances': distances
    }

def check_data_drift():
    """
    Monitor data drift using Evidently
    """
    config = load_config()
    
    print("🔍 Starting drift detection...")
    
    # Load reference data (training data)
    reference_data = pd.read_csv(config['data']['features_path'])
    
    # Load current data (simulate new data - in production, this would be recent data)
    # For demo, we'll add some noise to simulate drift
    current_data = reference_data.copy()
    current_data = current_data + np.random.normal(0, 0.1, current_data.shape)
    
    # Remove CustomerID if present
    if 'CustomerID' in reference_data.columns:
        reference_data = reference_data.drop('CustomerID', axis=1)
        current_data = current_data.drop('CustomerID', axis=1)
    
    # Create Evidently report
    report = Report(metrics=[
        DataDriftPreset(),
        DataQualityPreset(),
        DatasetDriftMetric()
    ])
    
    report.run(reference_data=reference_data, current_data=current_data)
    
    # Save report
    Path("reports/drift").mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = f"reports/drift/drift_report_{timestamp}.html"
    report.save_html(report_path)
    
    print(f"✅ Drift report saved: {report_path}")
    
    # Check cluster centroid drift
    model = joblib.load(config['api']['model_path'])
    reference_centroids = model.cluster_centers_
    
    # Refit on current data to get new centroids
    model_current = model.__class__(**model.get_params())
    model_current.fit(current_data)
    current_centroids = model_current.cluster_centers_
    
    centroid_drift = calculate_centroid_drift(
        reference_centroids, 
        current_centroids, 
        config['drift']['threshold']
    )
    
    # Save drift metrics
    drift_results = {
        'timestamp': timestamp,
        'centroid_drift': centroid_drift,
        'report_path': report_path
    }
    
    import json
    with open(f'reports/drift/drift_metrics_{timestamp}.json', 'w') as f:
        json.dump(drift_results, f, indent=4)
    
    print("\n✅ Drift detection complete!")
    
    if centroid_drift['drift_detected']:
        print("⚠️ WARNING: Significant drift detected! Consider retraining the model.")
    else:
        print("✅ No significant drift detected. Model is stable.")
    
    return drift_results

if __name__ == "__main__":
    check_data_drift()
