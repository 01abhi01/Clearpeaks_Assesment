"""
Exercise 2: Plotting Module

Reusable plotting functions to visualize revenue trends across different stores.
Supports both matplotlib and Plotly for interactive dashboards.
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Any
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime


def prepare_revenue_data(
    data: List[Dict[str, Any]],
    store_ids: Optional[List[str]] = None,
    time_granularity: str = "month"
) -> pd.DataFrame:
    """
    Prepare revenue data for plotting.
    
    Args:
        data: Raw sales data (list of transaction dictionaries)
        store_ids: List of store IDs to include. If None, includes all stores.
        time_granularity: Time aggregation level ('day', 'month', 'year')
        
    Returns:
        DataFrame with columns: store_id, time_period, total_sales
    """
    # Convert to DataFrame for easier manipulation
    df = pd.DataFrame(data)
    
    # Filter stores if specified
    if store_ids is not None:
        df = df[df["store_id"].isin(store_ids)]
    
    # Parse date
    df["date"] = pd.to_datetime(df["date"])
    
    # Create time period column based on granularity
    if time_granularity == "day":
        df["time_period"] = df["date"]
    elif time_granularity == "month":
        df["time_period"] = df["date"].dt.to_period("M").dt.to_timestamp()
    elif time_granularity == "year":
        df["time_period"] = df["date"].dt.to_period("Y").dt.to_timestamp()
    else:
        raise ValueError(f"Invalid time_granularity: {time_granularity}")
    
    # Aggregate by store and time period
    revenue_df = df.groupby(["store_id", "time_period"]).agg({
        "total_sales": "sum",
        "units_sold": "sum"
    }).reset_index()
    
    return revenue_df


def plot_revenue_trends(
    data: List[Dict[str, Any]],
    store_ids: Optional[List[str]] = None,
    time_granularity: str = "month",
    title: str = "Revenue Trends by Store",
    figsize: tuple = (14, 8),
    show_legend: bool = True,
    highlight_stores: Optional[List[str]] = None,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot historical revenue trends for specified stores using matplotlib.
    
    This function displays revenue over time for a given set of stores,
    allowing comparison of performance patterns.
    
    Args:
        data: Raw sales data (list of transaction dictionaries)
        store_ids: List of store IDs to display. If None, displays all stores.
        time_granularity: Time aggregation level ('day', 'month', 'year')
        title: Plot title
        figsize: Figure size (width, height)
        show_legend: Whether to show legend
        highlight_stores: List of store IDs to highlight with thicker lines
        save_path: If provided, saves the figure to this path
        
    Returns:
        matplotlib Figure object
        
    Example:
        # Plot all stores
        fig = plot_revenue_trends(data)
        
        # Plot specific stores
        fig = plot_revenue_trends(data, store_ids=['ST-00000001', 'ST-00000002'])
        
        # Plot by month with highlighted top performer
        fig = plot_revenue_trends(data, time_granularity='month', 
                                  highlight_stores=['ST-00000042'])
    """
    # Prepare data
    revenue_df = prepare_revenue_data(data, store_ids, time_granularity)
    
    # Get unique stores (sorted)
    stores = sorted(revenue_df["store_id"].unique())
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Color palette
    colors = plt.cm.tab20(np.linspace(0, 1, min(len(stores), 20)))
    color_map = {store: colors[i % 20] for i, store in enumerate(stores)}
    
    # Plot each store
    for store_id in stores:
        store_data = revenue_df[revenue_df["store_id"] == store_id].sort_values("time_period")
        
        # Determine line style
        linewidth = 2.5 if highlight_stores and store_id in highlight_stores else 1.0
        alpha = 1.0 if highlight_stores and store_id in highlight_stores else 0.7
        zorder = 10 if highlight_stores and store_id in highlight_stores else 1
        
        ax.plot(
            store_data["time_period"],
            store_data["total_sales"],
            label=store_id,
            color=color_map[store_id],
            linewidth=linewidth,
            alpha=alpha,
            zorder=zorder
        )
    
    # Formatting
    ax.set_xlabel("Time Period", fontsize=12)
    ax.set_ylabel("Revenue ($)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    
    # Format y-axis with dollar signs and thousands separators
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    
    # Format x-axis dates
    if time_granularity == "month":
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    elif time_granularity == "year":
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    # Grid
    ax.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    
    # Legend
    if show_legend and len(stores) <= 15:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9)
        plt.tight_layout()
    elif show_legend:
        # For many stores, show only highlighted ones in legend
        if highlight_stores:
            handles, labels = ax.get_legend_handles_labels()
            highlighted_idx = [i for i, l in enumerate(labels) if l in highlight_stores]
            ax.legend(
                [handles[i] for i in highlighted_idx],
                [labels[i] for i in highlighted_idx],
                loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9
            )
            plt.tight_layout()
    
    # Save if path provided
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")
    
    return fig


def plot_revenue_trends_plotly(
    data: List[Dict[str, Any]],
    store_ids: Optional[List[str]] = None,
    time_granularity: str = "month",
    title: str = "Revenue Trends by Store",
    height: int = 600,
    highlight_stores: Optional[List[str]] = None
):
    """
    Create an interactive Plotly figure for revenue trends.
    
    This is ideal for Streamlit dashboards where interactivity is desired.
    
    Args:
        data: Raw sales data (list of transaction dictionaries)
        store_ids: List of store IDs to display. If None, displays all stores.
        time_granularity: Time aggregation level ('day', 'month', 'year')
        title: Plot title
        height: Figure height in pixels
        highlight_stores: List of store IDs to highlight
        
    Returns:
        Plotly Figure object
    """
    import plotly.express as px
    import plotly.graph_objects as go
    
    # Prepare data
    revenue_df = prepare_revenue_data(data, store_ids, time_granularity)
    revenue_df = revenue_df.sort_values(["store_id", "time_period"])
    
    # Create interactive line plot
    fig = px.line(
        revenue_df,
        x="time_period",
        y="total_sales",
        color="store_id",
        title=title,
        labels={
            "time_period": "Time Period",
            "total_sales": "Revenue ($)",
            "store_id": "Store ID"
        },
        height=height
    )
    
    # Highlight specific stores if requested
    if highlight_stores:
        for trace in fig.data:
            if trace.name in highlight_stores:
                trace.line.width = 4
            else:
                trace.line.width = 1
                trace.opacity = 0.5
    
    # Update layout
    fig.update_layout(
        xaxis_title="Time Period",
        yaxis_title="Revenue ($)",
        yaxis_tickformat="$,.0f",
        legend_title="Store ID",
        hovermode="x unified"
    )
    
    return fig


def plot_store_comparison(
    data: List[Dict[str, Any]],
    top_n: int = 10,
    metric: str = "total_sales",
    title: str = "Top Stores by Revenue"
) -> plt.Figure:
    """
    Create a bar chart comparing stores by total revenue.
    
    Args:
        data: Raw sales data
        top_n: Number of top stores to show
        metric: Metric to compare ('total_sales', 'units_sold')
        title: Chart title
        
    Returns:
        matplotlib Figure object
    """
    df = pd.DataFrame(data)
    
    # Aggregate by store
    store_totals = df.groupby("store_id").agg({
        "total_sales": "sum",
        "units_sold": "sum"
    }).reset_index()
    
    # Sort and get top N
    store_totals = store_totals.sort_values(metric, ascending=False).head(top_n)
    
    # Create bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, top_n))[::-1]
    
    bars = ax.barh(
        store_totals["store_id"],
        store_totals[metric],
        color=colors
    )
    
    # Add value labels
    for bar, val in zip(bars, store_totals[metric]):
        if metric == "total_sales":
            label = f"${val:,.0f}"
        else:
            label = f"{val:,.0f}"
        ax.text(val, bar.get_y() + bar.get_height()/2, f"  {label}", 
                va="center", fontsize=9)
    
    ax.set_xlabel("Total Revenue ($)" if metric == "total_sales" else "Units Sold")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.invert_yaxis()  # Highest at top
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    
    plt.tight_layout()
    return fig


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    import os
    import json
    
    # Load data
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "daily_sales.json")
    
    print("Loading sales data...")
    with open(data_path, "r") as f:
        data = json.load(f)
    print(f"Loaded {len(data):,} transactions\n")
    
    # Example 1: Plot all stores
    print("Creating plot for all stores...")
    fig1 = plot_revenue_trends(data, time_granularity="month", 
                               title="Monthly Revenue - All Stores",
                               show_legend=False)
    fig1.savefig(os.path.join(base_dir, "output", "all_stores_revenue.png"), 
                 dpi=150, bbox_inches="tight")
    print("Saved: output/all_stores_revenue.png\n")
    
    # Example 2: Plot specific stores
    print("Creating plot for specific stores...")
    selected_stores = ["ST-00000001", "ST-00000042", "ST-ECOM"]
    fig2 = plot_revenue_trends(data, store_ids=selected_stores,
                               time_granularity="month",
                               title="Monthly Revenue - Selected Stores")
    fig2.savefig(os.path.join(base_dir, "output", "selected_stores_revenue.png"),
                 dpi=150, bbox_inches="tight")
    print("Saved: output/selected_stores_revenue.png\n")
    
    # Example 3: Top stores comparison
    print("Creating top stores comparison...")
    fig3 = plot_store_comparison(data, top_n=15)
    fig3.savefig(os.path.join(base_dir, "output", "top_stores_comparison.png"),
                 dpi=150, bbox_inches="tight")
    print("Saved: output/top_stores_comparison.png\n")
    
    print("All plots created successfully!")
    plt.show()
