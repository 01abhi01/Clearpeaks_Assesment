"""
Exercise 5: Sales Forecasting Module

Load and use the pre-trained Prophet model to forecast future sales.
Provides functions to generate forecasts and visualize predictions.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
import joblib
import os
from datetime import datetime, timedelta

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("Warning: Prophet not installed. Install with: pip install prophet")


def load_forecast_model(model_path: Optional[str] = None) -> Any:
    """
    Load the pre-trained Prophet forecasting model.
    
    Args:
        model_path: Path to the model file. If None, uses default path.
        
    Returns:
        Loaded Prophet model
    """
    if model_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, "model.pkl")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    model = joblib.load(model_path)
    return model


def prepare_data_for_forecast(
    df: pd.DataFrame,
    date_col: str = "date",
    value_col: str = "total_sales",
    store_id: Optional[str] = None
) -> pd.DataFrame:
    """
    Prepare sales data for Prophet model (requires 'ds' and 'y' columns).
    
    Args:
        df: Input DataFrame with sales data
        date_col: Name of the date column
        value_col: Name of the value column to forecast
        store_id: Optional store ID to filter data
        
    Returns:
        DataFrame formatted for Prophet (columns: ds, y)
    """
    data = df.copy()
    
    # Filter by store if specified
    if store_id is not None:
        data = data[data["store_id"] == store_id]
    
    # Aggregate to daily level if needed
    if date_col in data.columns:
        data[date_col] = pd.to_datetime(data[date_col])
        
        # Aggregate daily sales
        daily_data = data.groupby(date_col)[value_col].sum().reset_index()
        
        # Rename for Prophet
        prophet_df = daily_data.rename(columns={date_col: "ds", value_col: "y"})
    else:
        prophet_df = data.rename(columns={date_col: "ds", value_col: "y"})
    
    prophet_df = prophet_df.sort_values("ds").reset_index(drop=True)
    
    return prophet_df


def generate_forecast(
    model: Any,
    periods: int = 90,
    freq: str = "D",
    include_history: bool = True
) -> pd.DataFrame:
    """
    Generate future forecast using the loaded Prophet model.
    
    Args:
        model: Trained Prophet model
        periods: Number of periods to forecast
        freq: Frequency of predictions ('D' for daily, 'W' for weekly, 'M' for monthly)
        include_history: Whether to include historical fitted values
        
    Returns:
        DataFrame with forecast (ds, yhat, yhat_lower, yhat_upper)
    """
    if not PROPHET_AVAILABLE:
        raise ImportError("Prophet is required for forecasting. Install with: pip install prophet")
    
    # Create future dataframe
    future = model.make_future_dataframe(periods=periods, freq=freq, include_history=include_history)
    
    # Generate forecast
    forecast = model.predict(future)
    
    # Select relevant columns
    result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    result.columns = ["date", "forecast", "lower_bound", "upper_bound"]
    
    return result


def forecast_next_n_days(
    model: Any,
    n_days: int = 30,
    start_date: Optional[str] = None
) -> pd.DataFrame:
    """
    Generate forecast for the next N days.
    
    Args:
        model: Trained Prophet model
        n_days: Number of days to forecast
        start_date: Starting date for forecast (YYYY-MM-DD). If None, uses last training date.
        
    Returns:
        DataFrame with daily forecasts
    """
    forecast = generate_forecast(model, periods=n_days, freq="D", include_history=False)
    
    if start_date is not None:
        start = pd.to_datetime(start_date)
        forecast = forecast[forecast["date"] > start]
    
    return forecast.head(n_days)


def get_forecast_summary(forecast_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate summary statistics from forecast results.
    
    Args:
        forecast_df: DataFrame with forecast results
        
    Returns:
        Dictionary with summary statistics
    """
    return {
        "forecast_start": forecast_df["date"].min().strftime("%Y-%m-%d"),
        "forecast_end": forecast_df["date"].max().strftime("%Y-%m-%d"),
        "total_days": len(forecast_df),
        "total_forecasted_revenue": forecast_df["forecast"].sum(),
        "avg_daily_revenue": forecast_df["forecast"].mean(),
        "min_daily_revenue": forecast_df["forecast"].min(),
        "max_daily_revenue": forecast_df["forecast"].max(),
        "lower_bound_total": forecast_df["lower_bound"].sum(),
        "upper_bound_total": forecast_df["upper_bound"].sum(),
        "forecast_range": (
            forecast_df["lower_bound"].sum(),
            forecast_df["upper_bound"].sum()
        )
    }


def get_monthly_forecast_summary(forecast_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate forecast to monthly level.
    
    Args:
        forecast_df: DataFrame with daily forecast results
        
    Returns:
        DataFrame with monthly aggregated forecasts
    """
    df = forecast_df.copy()
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M")
    
    monthly = df.groupby("month").agg({
        "forecast": "sum",
        "lower_bound": "sum",
        "upper_bound": "sum"
    }).reset_index()
    
    monthly["month"] = monthly["month"].astype(str)
    monthly.columns = ["month", "revenue_forecast", "lower_bound", "upper_bound"]
    
    return monthly


def plot_forecast_matplotlib(
    model: Any,
    forecast_df: pd.DataFrame = None,
    periods: int = 90,
    title: str = "Sales Forecast",
    figsize: Tuple[int, int] = (14, 8),
    save_path: Optional[str] = None
):
    """
    Plot forecast using matplotlib (Prophet's built-in plotting).
    
    Args:
        model: Trained Prophet model
        forecast_df: Pre-computed forecast DataFrame. If None, generates new forecast.
        periods: Number of periods to forecast (if forecast_df is None)
        title: Plot title
        figsize: Figure size
        save_path: Path to save the figure
        
    Returns:
        matplotlib Figure
    """
    import matplotlib.pyplot as plt
    
    if forecast_df is None:
        future = model.make_future_dataframe(periods=periods)
        forecast = model.predict(future)
    else:
        # Reconstruct Prophet format
        forecast = forecast_df.rename(columns={
            "date": "ds", "forecast": "yhat", 
            "lower_bound": "yhat_lower", "upper_bound": "yhat_upper"
        })
    
    fig = model.plot(forecast)
    fig.set_size_inches(figsize)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Sales ($)")
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    return fig


def plot_forecast_components_matplotlib(model: Any, forecast_df: pd.DataFrame = None, periods: int = 90):
    """
    Plot forecast components (trend, weekly, yearly seasonality).
    
    Args:
        model: Trained Prophet model
        forecast_df: Pre-computed forecast DataFrame
        periods: Number of periods if generating new forecast
        
    Returns:
        matplotlib Figure
    """
    if forecast_df is None:
        future = model.make_future_dataframe(periods=periods)
        forecast = model.predict(future)
    else:
        forecast = forecast_df.rename(columns={
            "date": "ds", "forecast": "yhat"
        })
        # Need full forecast with components
        future = model.make_future_dataframe(periods=periods)
        forecast = model.predict(future)
    
    fig = model.plot_components(forecast)
    
    return fig


def create_forecast_plotly(
    model: Any,
    historical_data: Optional[pd.DataFrame] = None,
    periods: int = 90,
    title: str = "Sales Forecast with Confidence Interval"
) -> Any:
    """
    Create interactive Plotly forecast visualization.
    
    Args:
        model: Trained Prophet model
        historical_data: Optional historical data to include
        periods: Number of periods to forecast
        title: Plot title
        
    Returns:
        Plotly Figure object
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError("Plotly required for interactive plots. Install with: pip install plotly")
    
    # Generate forecast
    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    
    fig = go.Figure()
    
    # Historical data (if available)
    if historical_data is not None:
        fig.add_trace(go.Scatter(
            x=historical_data["ds"],
            y=historical_data["y"],
            mode="markers",
            name="Historical Sales",
            marker=dict(color="black", size=3, opacity=0.5)
        ))
    
    # Confidence interval
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast["ds"], forecast["ds"][::-1]]),
        y=pd.concat([forecast["yhat_upper"], forecast["yhat_lower"][::-1]]),
        fill="toself",
        fillcolor="rgba(68, 68, 255, 0.2)",
        line=dict(color="rgba(255,255,255,0)"),
        name="95% Confidence Interval"
    ))
    
    # Forecast line
    fig.add_trace(go.Scatter(
        x=forecast["ds"],
        y=forecast["yhat"],
        mode="lines",
        name="Forecast",
        line=dict(color="blue", width=2)
    ))
    
    # Add vertical line at forecast start
    if historical_data is not None:
        last_historical = historical_data["ds"].max()
        fig.add_vline(
            x=last_historical,
            line_dash="dash",
            line_color="red",
            annotation_text="Forecast Start"
        )
    
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Sales ($)",
        height=500,
        hovermode="x unified",
        yaxis_tickformat="$,.0f"
    )
    
    return fig


def train_prophet_model(
    data: pd.DataFrame,
    yearly_seasonality: bool = True,
    weekly_seasonality: bool = True,
    daily_seasonality: bool = False,
    seasonality_mode: str = "multiplicative",
    changepoint_prior_scale: float = 0.05
) -> Any:
    """
    Train a new Prophet model on the provided data.
    
    This is useful if you want to retrain the model with new data.
    
    Args:
        data: DataFrame with 'ds' and 'y' columns
        yearly_seasonality: Include yearly seasonality
        weekly_seasonality: Include weekly seasonality  
        daily_seasonality: Include daily seasonality
        seasonality_mode: 'additive' or 'multiplicative'
        changepoint_prior_scale: Flexibility of trend changes
        
    Returns:
        Trained Prophet model
    """
    if not PROPHET_AVAILABLE:
        raise ImportError("Prophet is required. Install with: pip install prophet")
    
    model = Prophet(
        yearly_seasonality=yearly_seasonality,
        weekly_seasonality=weekly_seasonality,
        daily_seasonality=daily_seasonality,
        seasonality_mode=seasonality_mode,
        changepoint_prior_scale=changepoint_prior_scale
    )
    
    model.fit(data)
    
    return model


def save_model(model: Any, path: str):
    """Save a trained model to disk."""
    joblib.dump(model, path)
    print(f"Model saved to: {path}")


# ============================================================================
# Demo / CLI Usage
# ============================================================================

if __name__ == "__main__":
    import json
    
    print("=" * 60)
    print("ClearPeaks Sales Forecasting Demo")
    print("=" * 60)
    
    # Load model
    print("\n1. Loading pre-trained Prophet model...")
    model = load_forecast_model()
    print(f"   Model loaded successfully!")
    
    # Load historical data for context
    print("\n2. Loading historical data...")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "daily_sales.json")
    
    with open(data_path, "r") as f:
        data = json.load(f)
    
    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])
    
    # Prepare data
    prophet_data = prepare_data_for_forecast(df)
    print(f"   Historical data: {prophet_data['ds'].min().date()} to {prophet_data['ds'].max().date()}")
    print(f"   Total days: {len(prophet_data)}")
    
    # Generate 90-day forecast
    print("\n3. Generating 90-day forecast...")
    forecast = generate_forecast(model, periods=90)
    
    # Show summary
    summary = get_forecast_summary(forecast)
    print("\n4. Forecast Summary:")
    print(f"   Forecast Period: {summary['forecast_start']} to {summary['forecast_end']}")
    print(f"   Total Forecasted Revenue: ${summary['total_forecasted_revenue']:,.2f}")
    print(f"   Average Daily Revenue: ${summary['avg_daily_revenue']:,.2f}")
    print(f"   Forecast Range (95% CI): ${summary['lower_bound_total']:,.2f} - ${summary['upper_bound_total']:,.2f}")
    
    # Monthly breakdown
    print("\n5. Monthly Forecast Breakdown:")
    monthly = get_monthly_forecast_summary(forecast)
    for _, row in monthly.iterrows():
        print(f"   {row['month']}: ${row['revenue_forecast']:,.2f} "
              f"[${row['lower_bound']:,.2f} - ${row['upper_bound']:,.2f}]")
    
    print("\n" + "=" * 60)
    print("Forecasting module ready for deployment!")
    print("=" * 60)
