from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64
from datetime import timedelta

# Define customer entity
customer = Entity(
    name="customer_id",
    description="Customer identifier"
)

# Define feature source
customer_source = FileSource(
    path="../../data/processed/features.csv",
    timestamp_field="event_timestamp"
)

# Define feature view
customer_features = FeatureView(
    name="customer_features",
    entities=[customer],
    ttl=timedelta(days=365),
    schema=[
        Field(name="Age", dtype=Float32),
        Field(name="Annual_Income", dtype=Float32),
        Field(name="Spending_Score", dtype=Float32),
        Field(name="Recency", dtype=Float32),
        Field(name="Frequency", dtype=Float32),
        Field(name="Monetary", dtype=Float32),
    ],
    source=customer_source,
    online=True
)
