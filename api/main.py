from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import sys
sys.path.append('..')
from src.predict import predict_segment
import yaml

# Load config
with open('configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

app = FastAPI(
    title="Customer Segmentation API",
    description="Real-time customer clustering predictions",
    version="1.0.0"
)

class CustomerInput(BaseModel):
    Age: int = Field(..., ge=18, le=100, description="Customer age")
    Annual_Income: float = Field(..., gt=0, description="Annual income in currency")
    Spending_Score: int = Field(..., ge=1, le=100, description="Spending score (1-100)")
    Recency: int = Field(default=30, ge=0, description="Days since last purchase")
    Frequency: int = Field(default=10, ge=0, description="Number of purchases")
    Monetary: float = Field(default=1000, gt=0, description="Total amount spent")
    
    class Config:
        json_schema_extra = {
            "example": {
                "Age": 35,
                "Annual_Income": 50000,
                "Spending_Score": 60,
                "Recency": 30,
                "Frequency": 15,
                "Monetary": 5000
            }
        }

class PredictionResponse(BaseModel):
    customer_id: str = None
    cluster: int
    segment_description: str
    status: str = "success"

@app.get("/")
def root():
    return {
        "message": "Customer Segmentation API",
        "endpoints": {
            "/predict": "POST - Get customer segment prediction",
            "/health": "GET - Health check",
            "/docs": "GET - API documentation"
        }
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "model": "loaded"}

@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerInput):
    """
    Predict customer segment based on features
    
    Returns cluster ID and human-readable description
    """
    try:
        # Convert to dict
        customer_data = customer.model_dump()
        
        # Get prediction
        result = predict_segment(customer_data)
        
        return PredictionResponse(**result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/batch_predict")
def batch_predict(customers: list[CustomerInput]):
    """
    Predict segments for multiple customers
    """
    try:
        results = []
        for customer in customers:
            customer_data = customer.model_dump()
            result = predict_segment(customer_data)
            results.append(result)
        
        return {"predictions": results, "count": len(results)}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config['api']['host'], port=config['api']['port'])
