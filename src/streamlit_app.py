"""
Exercise 3 & 5: Streamlit Dashboard with Forecasting

Interactive dashboard for retail store performance analysis and sales forecasting.
Supports business discussions with stakeholders to identify top-performing stores
and predict future revenue using the pre-trained Prophet model.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os
from datetime import datetime, timedelta
import joblib


# ============================================================================
# Page Configuration
# ============================================================================

st.set_page_config(
    page_title="ClearPeaks Retail Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================================
# Data Loading (Cached)
# ============================================================================

@st.cache_data
def load_data():
    """Load and cache the sales data."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "daily_sales.json")
    
    with open(data_path, "r") as f:
        data = json.load(f)
    
    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df["year_month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    
    return df


@st.cache_resource
def load_forecast_model():
    """Load and cache the Prophet forecasting model."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "model.pkl")
    
    try:
        model = joblib.load(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading forecast model: {e}")
        return None


@st.cache_data
def generate_forecast(_model, periods: int = 90):
    """Generate forecast using the Prophet model."""
    if _model is None:
        return None
    
    try:
        future = _model.make_future_dataframe(periods=periods, freq="D")
        forecast = _model.predict(future)
        return forecast
    except Exception as e:
        st.error(f"Error generating forecast: {e}")
        return None


@st.cache_data
def compute_store_metrics(df):
    """Compute comprehensive metrics for each store."""
    store_metrics = df.groupby("store_id").agg({
        "total_sales": ["sum", "mean", "std"],
        "units_sold": ["sum", "mean"],
        "date": ["min", "max", "nunique"]
    }).reset_index()
    
    # Flatten column names
    store_metrics.columns = [
        "store_id", "total_revenue", "avg_daily_revenue", "revenue_std",
        "total_units", "avg_daily_units", "first_date", "last_date", "active_days"
    ]
    
    # Calculate additional metrics
    store_metrics["revenue_cv"] = store_metrics["revenue_std"] / store_metrics["avg_daily_revenue"]
    store_metrics["revenue_per_unit"] = store_metrics["total_revenue"] / store_metrics["total_units"]
    
    # Rank stores
    store_metrics["revenue_rank"] = store_metrics["total_revenue"].rank(ascending=False).astype(int)
    
    return store_metrics.sort_values("total_revenue", ascending=False)


@st.cache_data
def compute_monthly_revenue(df):
    """Compute monthly revenue by store."""
    monthly = df.groupby(["store_id", "year_month"]).agg({
        "total_sales": "sum",
        "units_sold": "sum"
    }).reset_index()
    monthly.columns = ["store_id", "month", "revenue", "units"]
    return monthly


@st.cache_data  
def compute_category_breakdown(df):
    """Compute revenue breakdown by category per store."""
    category_data = df.groupby(["store_id", "product_category"]).agg({
        "total_sales": "sum",
        "units_sold": "sum"
    }).reset_index()
    return category_data


@st.cache_data
def compute_growth_metrics(df):
    """Calculate year-over-year growth for each store."""
    # Exclude 2025 as it's a partial year (only 1 day of data)
    df_full_years = df[df["year"] < 2025]
    
    yearly = df_full_years.groupby(["store_id", "year"])["total_sales"].sum().reset_index()
    yearly = yearly.pivot(index="store_id", columns="year", values="total_sales").reset_index()
    
    # Calculate YoY growth rates
    years = sorted([c for c in yearly.columns if isinstance(c, int)])
    for i in range(1, len(years)):
        prev_year = years[i-1]
        curr_year = years[i]
        yearly[f"growth_{curr_year}"] = ((yearly[curr_year] - yearly[prev_year]) / yearly[prev_year] * 100).round(2)
    
    return yearly


# ============================================================================
# Visualization Functions
# ============================================================================

def plot_revenue_trends_interactive(monthly_data, selected_stores=None, highlight_top=None):
    """Create interactive revenue trend plot."""
    if selected_stores:
        plot_data = monthly_data[monthly_data["store_id"].isin(selected_stores)]
    else:
        plot_data = monthly_data
    
    fig = px.line(
        plot_data,
        x="month",
        y="revenue",
        color="store_id",
        title="Monthly Revenue Trends",
        labels={"month": "Month", "revenue": "Revenue ($)", "store_id": "Store"}
    )
    
    # Highlight top performer
    if highlight_top:
        for trace in fig.data:
            if trace.name == highlight_top:
                trace.line.width = 4
                trace.line.color = "#FF6B6B"
            else:
                trace.opacity = 0.4
    
    fig.update_layout(
        height=500,
        yaxis_tickformat="$,.0f",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=-0.3)
    )
    
    return fig


def plot_store_ranking(store_metrics, top_n=15):
    """Create horizontal bar chart for store ranking."""
    top_stores = store_metrics.head(top_n)
    
    fig = go.Figure()
    
    # Color scale based on rank
    colors = px.colors.sequential.Blues_r[:top_n]
    
    fig.add_trace(go.Bar(
        y=top_stores["store_id"],
        x=top_stores["total_revenue"],
        orientation="h",
        marker_color=colors,
        text=[f"${x:,.0f}" for x in top_stores["total_revenue"]],
        textposition="outside"
    ))
    
    fig.update_layout(
        title=f"Top {top_n} Stores by Total Revenue",
        xaxis_title="Total Revenue ($)",
        yaxis_title="Store ID",
        height=500,
        xaxis_tickformat="$,.0f",
        yaxis=dict(autorange="reversed")
    )
    
    return fig


def plot_category_pie(category_data, store_id):
    """Create pie chart for category breakdown."""
    store_data = category_data[category_data["store_id"] == store_id]
    
    fig = px.pie(
        store_data,
        values="total_sales",
        names="product_category",
        title=f"Revenue by Category - {store_id}",
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(height=400)
    
    return fig


def plot_growth_heatmap(growth_data, top_n=20):
    """Create heatmap of year-over-year growth."""
    growth_cols = [c for c in growth_data.columns if isinstance(c, str) and c.startswith("growth_")]
    
    # Get top N stores by total revenue
    top_stores = growth_data.head(top_n)
    
    # Prepare data for heatmap
    heatmap_data = top_stores[["store_id"] + growth_cols].set_index("store_id")
    heatmap_data.columns = [c.replace("growth_", "") for c in heatmap_data.columns]
    
    fig = px.imshow(
        heatmap_data.values,
        x=heatmap_data.columns,
        y=heatmap_data.index,
        color_continuous_scale="RdYlGn",
        aspect="auto",
        title="Year-over-Year Growth Rate (%)",
        labels={"x": "Year", "y": "Store ID", "color": "Growth %"}
    )
    
    fig.update_layout(height=600)
    
    return fig


def plot_consistency_scatter(store_metrics):
    """Scatter plot of revenue vs consistency (coefficient of variation)."""
    fig = px.scatter(
        store_metrics,
        x="total_revenue",
        y="revenue_cv",
        size="total_units",
        color="revenue_rank",
        hover_name="store_id",
        title="Revenue vs Consistency (Lower CV = More Consistent)",
        labels={
            "total_revenue": "Total Revenue ($)",
            "revenue_cv": "Coefficient of Variation",
            "revenue_rank": "Revenue Rank"
        },
        color_continuous_scale="Viridis_r"
    )
    
    fig.update_layout(
        height=500,
        xaxis_tickformat="$,.0f"
    )
    
    return fig


def plot_forecast_interactive(forecast_df, historical_df=None, title="Sales Forecast"):
    """Create interactive Plotly forecast visualization."""
    fig = go.Figure()
    
    # Historical data points (if available)
    if historical_df is not None:
        # Aggregate daily
        daily_hist = historical_df.groupby(historical_df["date"].dt.date)["total_sales"].sum().reset_index()
        daily_hist.columns = ["date", "sales"]
        daily_hist["date"] = pd.to_datetime(daily_hist["date"])
        
        fig.add_trace(go.Scatter(
            x=daily_hist["date"],
            y=daily_hist["sales"],
            mode="markers",
            name="Historical Sales",
            marker=dict(color="black", size=2, opacity=0.3)
        ))
    
    # Confidence interval (shaded area)
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_df["ds"], forecast_df["ds"][::-1]]),
        y=pd.concat([forecast_df["yhat_upper"], forecast_df["yhat_lower"][::-1]]),
        fill="toself",
        fillcolor="rgba(68, 68, 255, 0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="95% Confidence Interval",
        hoverinfo="skip"
    ))
    
    # Forecast line
    fig.add_trace(go.Scatter(
        x=forecast_df["ds"],
        y=forecast_df["yhat"],
        mode="lines",
        name="Forecast",
        line=dict(color="blue", width=2)
    ))
    
    # Add vertical line at forecast start (last historical date)
    if historical_df is not None:
        last_date = historical_df["date"].max()
        fig.add_vline(
            x=last_date,
            line_dash="dash",
            line_color="red",
            annotation_text="Forecast Start",
            annotation_position="top"
        )
    
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Daily Sales ($)",
        height=500,
        hovermode="x unified",
        yaxis_tickformat="$,.0f",
        legend=dict(orientation="h", yanchor="bottom", y=-0.2)
    )
    
    return fig


def plot_forecast_components(model, forecast_df):
    """Plot forecast trend and seasonality components."""
    # Create subplot with trend, weekly, and yearly
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=("Trend", "Weekly Seasonality", "Yearly Seasonality"),
        vertical_spacing=0.12
    )
    
    # Trend
    fig.add_trace(
        go.Scatter(x=forecast_df["ds"], y=forecast_df["trend"], 
                   mode="lines", name="Trend", line=dict(color="blue")),
        row=1, col=1
    )
    
    # Weekly seasonality
    if "weekly" in forecast_df.columns:
        weekly_data = forecast_df.groupby(forecast_df["ds"].dt.dayofweek).agg({
            "weekly": "mean"
        }).reset_index()
        weekly_data["day_name"] = weekly_data["ds"].map({
            0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"
        })
        
        fig.add_trace(
            go.Bar(x=weekly_data["day_name"], y=weekly_data["weekly"],
                   name="Weekly", marker_color="green"),
            row=2, col=1
        )
    
    # Yearly seasonality
    if "yearly" in forecast_df.columns:
        yearly_data = forecast_df.groupby(forecast_df["ds"].dt.month).agg({
            "yearly": "mean"
        }).reset_index()
        yearly_data["month_name"] = yearly_data["ds"].map({
            1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
            7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"
        })
        
        fig.add_trace(
            go.Bar(x=yearly_data["month_name"], y=yearly_data["yearly"],
                   name="Yearly", marker_color="orange"),
            row=3, col=1
        )
    
    fig.update_layout(height=700, showlegend=False)
    fig.update_yaxes(tickformat="$,.0f", row=1, col=1)
    
    return fig


# ============================================================================
# Main Dashboard
# ============================================================================

def render_store_analysis_page(df, store_metrics, monthly_data, category_data, growth_data):
    """Render the Store Analysis page."""
    # Header
    st.title("🏪 Store Performance Analysis")
    st.markdown("""
    **Objective:** Identify the top-performing store to serve as a model for operational excellence.
    
    This dashboard analyzes revenue performance across all stores to support the recommendation of a foundation store.
    """)
    
    all_stores = sorted(df["store_id"].unique())
    
    # Sidebar filters
    st.sidebar.header("🔧 Filters & Settings")
    
    # Store selection
    store_filter = st.sidebar.multiselect(
        "Select Stores to Compare",
        options=all_stores,
        default=None,
        help="Leave empty to show all stores"
    )
    
    # Time range filter
    min_date = df["date"].min().date()
    max_date = df["date"].max().date()
    
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    # Top N selector
    top_n = st.sidebar.slider("Number of Top Stores to Display", 5, 50, 15)
    
    # ========================================================================
    # Key Metrics Overview
    # ========================================================================
    
    st.header("📈 Executive Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Revenue",
            f"${df['total_sales'].sum():,.0f}",
            help="Total revenue across all stores"
        )
    
    with col2:
        st.metric(
            "Number of Stores",
            len(all_stores),
            help="Total number of stores in dataset"
        )
    
    with col3:
        top_store = store_metrics.iloc[0]
        st.metric(
            "🏆 Top Store",
            top_store["store_id"],
            f"${top_store['total_revenue']:,.0f}"
        )
    
    with col4:
        avg_store_revenue = store_metrics["total_revenue"].mean()
        st.metric(
            "Avg Store Revenue",
            f"${avg_store_revenue:,.0f}",
            help="Average total revenue per store"
        )
    
    # ========================================================================
    # Store Rankings
    # ========================================================================
    
    st.header("🏆 Store Performance Rankings")
    
    tab1, tab2 = st.tabs(["📊 Bar Chart", "📋 Data Table"])
    
    with tab1:
        st.plotly_chart(plot_store_ranking(store_metrics, top_n), use_container_width=True)
    
    with tab2:
        display_metrics = store_metrics[["store_id", "revenue_rank", "total_revenue", 
                                          "avg_daily_revenue", "total_units", "revenue_cv"]].copy()
        display_metrics.columns = ["Store ID", "Rank", "Total Revenue", "Avg Daily Revenue", 
                                   "Total Units", "Revenue CV"]
        
        # Format columns
        display_metrics["Total Revenue"] = display_metrics["Total Revenue"].apply(lambda x: f"${x:,.2f}")
        display_metrics["Avg Daily Revenue"] = display_metrics["Avg Daily Revenue"].apply(lambda x: f"${x:,.2f}")
        display_metrics["Total Units"] = display_metrics["Total Units"].apply(lambda x: f"{x:,.0f}")
        display_metrics["Revenue CV"] = display_metrics["Revenue CV"].apply(lambda x: f"{x:.3f}")
        
        st.dataframe(display_metrics.head(top_n), use_container_width=True, hide_index=True)
    
    # ========================================================================
    # Revenue Trends
    # ========================================================================
    
    st.header("📉 Revenue Trends Over Time")
    
    # Get top performer for highlighting
    top_performer = store_metrics.iloc[0]["store_id"]
    
    highlight_option = st.checkbox(f"Highlight Top Performer ({top_performer})", value=True)
    
    selected_for_plot = store_filter if store_filter else None
    highlight = top_performer if highlight_option else None
    
    st.plotly_chart(
        plot_revenue_trends_interactive(monthly_data, selected_for_plot, highlight),
        use_container_width=True
    )
    
    # ========================================================================
    # Deep Dive: Top Store Analysis
    # ========================================================================
    
    st.header("🔍 Deep Dive: Store Analysis")
    
    selected_store = st.selectbox(
        "Select Store for Detailed Analysis",
        options=all_stores,
        index=all_stores.index(top_performer) if top_performer in all_stores else 0
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Category breakdown
        st.plotly_chart(plot_category_pie(category_data, selected_store), use_container_width=True)
    
    with col2:
        # Store-specific metrics
        selected_metrics = store_metrics[store_metrics["store_id"] == selected_store].iloc[0]
        
        st.subheader(f"📊 {selected_store} Metrics")
        
        metrics_col1, metrics_col2 = st.columns(2)
        
        with metrics_col1:
            st.metric("Revenue Rank", f"#{int(selected_metrics['revenue_rank'])}")
            st.metric("Total Revenue", f"${selected_metrics['total_revenue']:,.2f}")
            st.metric("Total Units Sold", f"{selected_metrics['total_units']:,.0f}")
        
        with metrics_col2:
            st.metric("Avg Daily Revenue", f"${selected_metrics['avg_daily_revenue']:,.2f}")
            st.metric("Revenue per Unit", f"${selected_metrics['revenue_per_unit']:.2f}")
            st.metric("Consistency (CV)", f"{selected_metrics['revenue_cv']:.3f}")
    
    # ========================================================================
    # Growth Analysis
    # ========================================================================
    
    st.header("📈 Year-over-Year Growth Analysis")
    
    st.plotly_chart(plot_growth_heatmap(growth_data, top_n), use_container_width=True)
    
    # ========================================================================
    # Consistency vs Performance
    # ========================================================================
    
    st.header("⚖️ Revenue vs Consistency Analysis")
    
    st.markdown("""
    This scatter plot helps identify stores that are both **high-performing** (high revenue) 
    and **consistent** (low coefficient of variation). The ideal store is in the **bottom-right** quadrant.
    """)
    
    st.plotly_chart(plot_consistency_scatter(store_metrics), use_container_width=True)
    
    # ========================================================================
    # Recommendation Section
    # ========================================================================
    
    st.header("💡 Recommendation")
    
    st.markdown(f"""
    ### Recommended Foundation Store: **{top_performer}**
    
    Based on the analysis, **{top_performer}** is recommended as the foundation store for the following reasons:
    
    1. **Highest Total Revenue**: ${store_metrics.iloc[0]['total_revenue']:,.2f} in total sales
    2. **Strong Consistency**: Revenue coefficient of variation of {store_metrics.iloc[0]['revenue_cv']:.3f}
    3. **Sustained Performance**: Consistent growth across multiple years
    4. **Balanced Product Mix**: Diverse category sales indicating robust operations
    
    The management team should analyze this store's:
    - Operational processes and best practices
    - Staff training and management approaches  
    - Customer engagement strategies
    - Inventory management techniques
    - Local market positioning
    
    These insights can then be adapted and implemented across other stores to improve overall company performance.
    """)


def render_forecasting_page(df, model):
    """Render the Sales Forecasting page."""
    st.title("🔮 Sales Forecasting")
    st.markdown("""
    **Objective:** Predict future sales revenue using the pre-trained Prophet time series model.
    
    This module uses Facebook Prophet to generate forecasts with confidence intervals, 
    helping with inventory planning, staffing, and financial projections.
    """)
    
    if model is None:
        st.error("⚠️ Forecast model not available. Please ensure `model.pkl` exists in the project root.")
        return
    
    # Sidebar controls
    st.sidebar.header("🔧 Forecast Settings")
    
    forecast_periods = st.sidebar.slider(
        "Forecast Horizon (days)",
        min_value=7,
        max_value=365,
        value=90,
        step=7,
        help="Number of days to forecast into the future"
    )
    
    show_history = st.sidebar.checkbox("Show Historical Data", value=True)
    show_components = st.sidebar.checkbox("Show Forecast Components", value=False)
    
    # Generate forecast
    with st.spinner("Generating forecast..."):
        forecast = generate_forecast(model, periods=forecast_periods)
    
    if forecast is None:
        st.error("Failed to generate forecast.")
        return
    
    # Separate historical fitted values and future predictions
    last_historical_date = df["date"].max()
    future_forecast = forecast[forecast["ds"] > last_historical_date].copy()
    
    # ========================================================================
    # Forecast Summary Metrics
    # ========================================================================
    
    st.header("📊 Forecast Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Forecast Period",
            f"{forecast_periods} days",
            help="Number of days forecasted"
        )
    
    with col2:
        total_forecasted = future_forecast["yhat"].sum()
        st.metric(
            "Total Forecasted Revenue",
            f"${total_forecasted:,.0f}",
            help="Sum of forecasted daily revenue"
        )
    
    with col3:
        avg_daily = future_forecast["yhat"].mean()
        st.metric(
            "Avg Daily Revenue",
            f"${avg_daily:,.0f}",
            help="Average forecasted daily revenue"
        )
    
    with col4:
        # Compare to historical average
        hist_avg = df.groupby(df["date"].dt.date)["total_sales"].sum().mean()
        change_pct = ((avg_daily - hist_avg) / hist_avg) * 100
        st.metric(
            "vs Historical Avg",
            f"{change_pct:+.1f}%",
            help="Comparison to historical daily average"
        )
    
    # ========================================================================
    # Interactive Forecast Plot
    # ========================================================================
    
    st.header("📈 Forecast Visualization")
    
    historical_data = df if show_history else None
    
    fig = plot_forecast_interactive(
        forecast, 
        historical_df=historical_data,
        title=f"{forecast_periods}-Day Sales Forecast"
    )
    st.plotly_chart(fig, use_container_width=True)
    
    st.info("""
    💡 **How to read this chart:**
    - **Blue line**: Predicted sales (point forecast)
    - **Blue shaded area**: 95% confidence interval
    - **Black dots**: Historical actual sales (if enabled)
    - **Red dashed line**: Start of forecast period
    """)
    
    # ========================================================================
    # Forecast Components (Optional)
    # ========================================================================
    
    if show_components:
        st.header("🔍 Forecast Components")
        
        st.markdown("""
        The Prophet model decomposes the time series into:
        - **Trend**: Long-term growth or decline pattern
        - **Weekly Seasonality**: Day-of-week patterns
        - **Yearly Seasonality**: Month-of-year patterns
        """)
        
        components_fig = plot_forecast_components(model, forecast)
        st.plotly_chart(components_fig, use_container_width=True)
    
    # ========================================================================
    # Monthly Forecast Breakdown
    # ========================================================================
    
    st.header("📅 Monthly Forecast Breakdown")
    
    # Aggregate future forecast by month
    future_forecast["month"] = future_forecast["ds"].dt.to_period("M").astype(str)
    monthly_forecast = future_forecast.groupby("month").agg({
        "yhat": "sum",
        "yhat_lower": "sum",
        "yhat_upper": "sum"
    }).reset_index()
    monthly_forecast.columns = ["Month", "Forecast", "Lower Bound (95%)", "Upper Bound (95%)"]
    
    # Create bar chart
    fig_monthly = go.Figure()
    
    fig_monthly.add_trace(go.Bar(
        x=monthly_forecast["Month"],
        y=monthly_forecast["Forecast"],
        name="Forecast",
        marker_color="steelblue",
        error_y=dict(
            type="data",
            symmetric=False,
            array=monthly_forecast["Upper Bound (95%)"] - monthly_forecast["Forecast"],
            arrayminus=monthly_forecast["Forecast"] - monthly_forecast["Lower Bound (95%)"],
            color="darkblue"
        )
    ))
    
    fig_monthly.update_layout(
        title="Monthly Revenue Forecast with Confidence Intervals",
        xaxis_title="Month",
        yaxis_title="Revenue ($)",
        yaxis_tickformat="$,.0f",
        height=400
    )
    
    st.plotly_chart(fig_monthly, use_container_width=True)
    
    # Monthly table
    monthly_display = monthly_forecast.copy()
    monthly_display["Forecast"] = monthly_display["Forecast"].apply(lambda x: f"${x:,.2f}")
    monthly_display["Lower Bound (95%)"] = monthly_display["Lower Bound (95%)"].apply(lambda x: f"${x:,.2f}")
    monthly_display["Upper Bound (95%)"] = monthly_display["Upper Bound (95%)"].apply(lambda x: f"${x:,.2f}")
    
    st.dataframe(monthly_display, use_container_width=True, hide_index=True)
    
    # ========================================================================
    # Download Forecast
    # ========================================================================
    
    st.header("📥 Export Forecast Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Daily forecast download
        daily_export = future_forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
        daily_export.columns = ["Date", "Forecast", "Lower_Bound_95", "Upper_Bound_95"]
        daily_export["Date"] = daily_export["Date"].dt.strftime("%Y-%m-%d")
        
        csv_daily = daily_export.to_csv(index=False)
        st.download_button(
            label="📊 Download Daily Forecast (CSV)",
            data=csv_daily,
            file_name=f"daily_forecast_{forecast_periods}days.csv",
            mime="text/csv"
        )
    
    with col2:
        # Monthly forecast download
        csv_monthly = monthly_forecast.to_csv(index=False)
        st.download_button(
            label="📅 Download Monthly Forecast (CSV)",
            data=csv_monthly,
            file_name=f"monthly_forecast_{forecast_periods}days.csv",
            mime="text/csv"
        )


def main():
    # Load data
    with st.spinner("Loading data..."):
        df = load_data()
        store_metrics = compute_store_metrics(df)
        monthly_data = compute_monthly_revenue(df)
        category_data = compute_category_breakdown(df)
        growth_data = compute_growth_metrics(df)
        model = load_forecast_model()
    
    # Sidebar navigation
    st.sidebar.title("🧭 Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["📊 Store Analysis", "🔮 Sales Forecast"],
        label_visibility="collapsed"
    )
    
    st.sidebar.markdown("---")
    
    # Render selected page
    if page == "📊 Store Analysis":
        render_store_analysis_page(df, store_metrics, monthly_data, category_data, growth_data)
    else:
        render_forecasting_page(df, model)
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📥 Export Data")
    
    if st.sidebar.button("Download Store Metrics (CSV)"):
        csv = store_metrics.to_csv(index=False)
        st.sidebar.download_button(
            label="Download CSV",
            data=csv,
            file_name="store_metrics.csv",
            mime="text/csv"
        )


if __name__ == "__main__":
    main()
