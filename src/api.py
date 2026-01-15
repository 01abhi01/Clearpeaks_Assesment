"""
Exercise 5: FastAPI Deployment for Sales Forecasting

REST API service to expose the Prophet forecasting model for predictions.
Allows external systems to request sales forecasts via HTTP endpoints.
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime, date
import json

# Initialize FastAPI app
app = FastAPI(
    title="ClearPeaks Sales Forecasting API",
    description="""
    REST API for sales forecasting using Prophet time series model.
    
    ## Features
    - Generate daily/weekly/monthly sales forecasts
    - Get forecast with confidence intervals
    - Retrieve historical data statistics
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Pydantic Models (Request/Response Schemas)
# ============================================================================

class ForecastRequest(BaseModel):
    """Request model for forecast generation."""
    periods: int = Field(default=30, ge=1, le=365, description="Number of days to forecast")
    
    class Config:
        json_schema_extra = {
            "example": {
                "periods": 30
            }
        }


class DailyForecast(BaseModel):
    """Single day forecast."""
    date: str
    forecast: float
    lower_bound: float
    upper_bound: float


class ForecastResponse(BaseModel):
    """Response model for forecast results."""
    forecast_start: str
    forecast_end: str
    total_periods: int
    total_forecasted_revenue: float
    average_daily_revenue: float
    forecasts: List[DailyForecast]


class MonthlyForecast(BaseModel):
    """Monthly aggregated forecast."""
    month: str
    forecast: float
    lower_bound: float
    upper_bound: float


class MonthlyForecastResponse(BaseModel):
    """Response model for monthly forecast."""
    total_months: int
    forecasts: List[MonthlyForecast]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    data_loaded: bool
    timestamp: str


class StoreMetric(BaseModel):
    """Store performance metric."""
    store_id: str
    rank: int
    total_revenue: float
    avg_daily_revenue: float
    total_units: int


class StoreMetricsResponse(BaseModel):
    """Response for store metrics endpoint."""
    total_stores: int
    stores: List[StoreMetric]


# ============================================================================
# Global State (Model & Data Loading)
# ============================================================================

# Global variables for model and data
_model = None
_data = None
_data_df = None


def get_base_dir():
    """Get the base directory of the project."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model():
    """Load the Prophet forecasting model."""
    global _model
    if _model is None:
        model_path = os.path.join(get_base_dir(), "model.pkl")
        if os.path.exists(model_path):
            _model = joblib.load(model_path)
        else:
            raise FileNotFoundError(f"Model not found: {model_path}")
    return _model


def load_data():
    """Load the sales data."""
    global _data, _data_df
    if _data is None:
        data_path = os.path.join(get_base_dir(), "daily_sales.json")
        if os.path.exists(data_path):
            with open(data_path, "r") as f:
                _data = json.load(f)
            _data_df = pd.DataFrame(_data)
            _data_df["date"] = pd.to_datetime(_data_df["date"])
        else:
            raise FileNotFoundError(f"Data not found: {data_path}")
    return _data, _data_df


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "ClearPeaks Sales Forecasting API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health and model status."""
    model_loaded = False
    data_loaded = False
    
    try:
        load_model()
        model_loaded = True
    except Exception:
        pass
    
    try:
        load_data()
        data_loaded = True
    except Exception:
        pass
    
    return HealthResponse(
        status="healthy" if model_loaded and data_loaded else "degraded",
        model_loaded=model_loaded,
        data_loaded=data_loaded,
        timestamp=datetime.now().isoformat()
    )


@app.get("/forecast", response_model=ForecastResponse, tags=["Forecasting"])
async def get_forecast(
    periods: int = Query(default=30, ge=1, le=365, description="Number of days to forecast")
):
    """
    Generate sales forecast for specified number of days.
    
    - **periods**: Number of days to forecast (1-365)
    
    Returns daily forecasts with 95% confidence intervals.
    """
    try:
        model = load_model()
        _, df = load_data()
        
        # Generate forecast
        future = model.make_future_dataframe(periods=periods, freq="D")
        forecast = model.predict(future)
        
        # Get only future predictions
        last_date = df["date"].max()
        future_forecast = forecast[forecast["ds"] > last_date].copy()
        
        # Build response
        forecasts = []
        for _, row in future_forecast.iterrows():
            forecasts.append(DailyForecast(
                date=row["ds"].strftime("%Y-%m-%d"),
                forecast=round(row["yhat"], 2),
                lower_bound=round(row["yhat_lower"], 2),
                upper_bound=round(row["yhat_upper"], 2)
            ))
        
        return ForecastResponse(
            forecast_start=future_forecast["ds"].min().strftime("%Y-%m-%d"),
            forecast_end=future_forecast["ds"].max().strftime("%Y-%m-%d"),
            total_periods=len(forecasts),
            total_forecasted_revenue=round(future_forecast["yhat"].sum(), 2),
            average_daily_revenue=round(future_forecast["yhat"].mean(), 2),
            forecasts=forecasts
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/forecast/monthly", response_model=MonthlyForecastResponse, tags=["Forecasting"])
async def get_monthly_forecast(
    periods: int = Query(default=90, ge=30, le=365, description="Number of days to forecast")
):
    """
    Generate monthly aggregated sales forecast.
    
    - **periods**: Number of days to forecast (aggregated by month)
    
    Returns monthly forecasts with confidence intervals.
    """
    try:
        model = load_model()
        _, df = load_data()
        
        # Generate forecast
        future = model.make_future_dataframe(periods=periods, freq="D")
        forecast = model.predict(future)
        
        # Get only future predictions
        last_date = df["date"].max()
        future_forecast = forecast[forecast["ds"] > last_date].copy()
        
        # Aggregate by month
        future_forecast["month"] = future_forecast["ds"].dt.to_period("M").astype(str)
        monthly = future_forecast.groupby("month").agg({
            "yhat": "sum",
            "yhat_lower": "sum",
            "yhat_upper": "sum"
        }).reset_index()
        
        # Build response
        forecasts = []
        for _, row in monthly.iterrows():
            forecasts.append(MonthlyForecast(
                month=row["month"],
                forecast=round(row["yhat"], 2),
                lower_bound=round(row["yhat_lower"], 2),
                upper_bound=round(row["yhat_upper"], 2)
            ))
        
        return MonthlyForecastResponse(
            total_months=len(forecasts),
            forecasts=forecasts
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stores", response_model=StoreMetricsResponse, tags=["Analytics"])
async def get_store_metrics(
    top_n: int = Query(default=10, ge=1, le=100, description="Number of top stores to return")
):
    """
    Get top performing stores by revenue.
    
    - **top_n**: Number of stores to return (sorted by revenue)
    """
    try:
        _, df = load_data()
        
        # Calculate store metrics
        store_metrics = df.groupby("store_id").agg({
            "total_sales": ["sum", "mean"],
            "units_sold": "sum"
        }).reset_index()
        
        store_metrics.columns = ["store_id", "total_revenue", "avg_daily_revenue", "total_units"]
        store_metrics = store_metrics.sort_values("total_revenue", ascending=False)
        store_metrics["rank"] = range(1, len(store_metrics) + 1)
        
        # Get top N
        top_stores = store_metrics.head(top_n)
        
        stores = []
        for _, row in top_stores.iterrows():
            stores.append(StoreMetric(
                store_id=row["store_id"],
                rank=int(row["rank"]),
                total_revenue=round(row["total_revenue"], 2),
                avg_daily_revenue=round(row["avg_daily_revenue"], 2),
                total_units=int(row["total_units"])
            ))
        
        return StoreMetricsResponse(
            total_stores=len(store_metrics),
            stores=stores
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stores/{store_id}", tags=["Analytics"])
async def get_store_details(store_id: str):
    """
    Get detailed metrics for a specific store.
    
    - **store_id**: The store identifier (e.g., ST-00000001)
    """
    try:
        _, df = load_data()
        
        store_df = df[df["store_id"] == store_id]
        
        if store_df.empty:
            raise HTTPException(status_code=404, detail=f"Store not found: {store_id}")
        
        # Calculate metrics
        total_revenue = store_df["total_sales"].sum()
        avg_daily = store_df.groupby(store_df["date"].dt.date)["total_sales"].sum().mean()
        total_units = store_df["units_sold"].sum()
        
        # Yearly breakdown
        yearly = store_df.groupby(store_df["date"].dt.year)["total_sales"].sum().to_dict()
        
        # Category breakdown
        categories = store_df.groupby("product_category")["total_sales"].sum().to_dict()
        
        return {
            "store_id": store_id,
            "total_revenue": round(total_revenue, 2),
            "avg_daily_revenue": round(avg_daily, 2),
            "total_units": int(total_units),
            "date_range": {
                "start": store_df["date"].min().strftime("%Y-%m-%d"),
                "end": store_df["date"].max().strftime("%Y-%m-%d")
            },
            "yearly_revenue": {str(k): round(v, 2) for k, v in yearly.items()},
            "category_revenue": {k: round(v, 2) for k, v in categories.items()}
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/data/summary", tags=["Data"])
async def get_data_summary():
    """Get summary statistics of the sales data."""
    try:
        _, df = load_data()
        
        daily_revenue = df.groupby(df["date"].dt.date)["total_sales"].sum()
        
        return {
            "total_records": len(df),
            "total_stores": df["store_id"].nunique(),
            "total_categories": df["product_category"].nunique(),
            "date_range": {
                "start": df["date"].min().strftime("%Y-%m-%d"),
                "end": df["date"].max().strftime("%Y-%m-%d"),
                "total_days": (df["date"].max() - df["date"].min()).days + 1
            },
            "revenue_stats": {
                "total": round(df["total_sales"].sum(), 2),
                "daily_mean": round(daily_revenue.mean(), 2),
                "daily_std": round(daily_revenue.std(), 2),
                "daily_min": round(daily_revenue.min(), 2),
                "daily_max": round(daily_revenue.max(), 2)
            },
            "categories": df["product_category"].unique().tolist()
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Run with uvicorn
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    print("=" * 60)
    print("Starting ClearPeaks Sales Forecasting API")
    print("=" * 60)
    print("\nEndpoints:")
    print("  - API Docs:     http://localhost:8000/docs")
    print("  - Health Check: http://localhost:8000/health")
    print("  - Forecast:     http://localhost:8000/forecast?periods=30")
    print("  - Stores:       http://localhost:8000/stores?top_n=10")
    print("=" * 60)
    
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
