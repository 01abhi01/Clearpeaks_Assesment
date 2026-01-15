"""
Exercise 1: Data Preprocessing Module

Extended summarize_sales function with time dimension capabilities.
Allows aggregation by day, month, or year on top of any group key.
"""

from datetime import datetime
from typing import Dict, List, Any, Optional, Literal
import json


TimeGranularity = Literal["day", "month", "year"]


def extract_time_key(date_str: str, time_granularity: Optional[TimeGranularity]) -> Optional[str]:
    """
    Extract the appropriate time key from a date string based on granularity.
    
    Args:
        date_str: Date string in format 'YYYY-MM-DD'
        time_granularity: 'day', 'month', 'year', or None
        
    Returns:
        Formatted time key or None if no time aggregation
    """
    if time_granularity is None:
        return None
    
    try:
        date_obj = datetime.strptime(date_str, "%Y-%m-%d")
        
        if time_granularity == "day":
            return date_str  # Keep full date: 2019-01-01
        elif time_granularity == "month":
            return date_obj.strftime("%Y-%m")  # Year-Month: 2019-01
        elif time_granularity == "year":
            return str(date_obj.year)  # Year only: 2019
        else:
            raise ValueError(f"Invalid time_granularity: {time_granularity}")
    except ValueError as e:
        # Handle invalid date formats gracefully
        return None


def summarize_sales(
    data: List[Dict[str, Any]],
    group_key: str,
    time_granularity: Optional[TimeGranularity] = None
) -> Dict[str, Dict[str, Any]]:
    """
    Summarize sales data by a given group key with optional time dimension.
    
    Extended from Thomas's original function to support time-based aggregation
    at day, month, or year granularity.
    
    Args:
        data: List of sales transaction dictionaries with keys:
              - date: Transaction date (YYYY-MM-DD format)
              - store_id: Store identifier
              - product_category: Product category
              - product_name: Product name
              - units_sold: Number of units sold
              - unit_price: Price per unit
              - total_sales: Total sales amount
        group_key: Field to group by (e.g., 'store_id', 'product_category')
        time_granularity: Optional time aggregation level ('day', 'month', 'year')
                         If None, aggregates across all time periods
    
    Returns:
        Dictionary with composite keys (group_key or group_key|time_key) mapping to:
        - count: Number of transactions
        - total_units: Total units sold
        - total_sales: Total revenue
        - total_price: Sum of unit prices (for average calculation)
        - avg_unit_price: Average price per unit
        - avg_units_per_txn: Average units per transaction
        
    Example:
        # Aggregate by store (no time dimension)
        result = summarize_sales(data, 'store_id')
        
        # Aggregate by store and month
        result = summarize_sales(data, 'store_id', 'month')
        # Keys will be like: 'ST-00000001|2019-01', 'ST-00000001|2019-02', etc.
        
        # Aggregate by product category and year
        result = summarize_sales(data, 'product_category', 'year')
    """
    result = {}
    
    for item in data:
        # Get the primary group key value
        key_value = item.get(group_key)
        if key_value is None:
            continue
        
        # Build composite key with time dimension if specified
        if time_granularity is not None:
            date_str = item.get("date")
            if date_str is None:
                continue
            time_key = extract_time_key(date_str, time_granularity)
            if time_key is None:
                continue
            composite_key = f"{key_value}|{time_key}"
        else:
            composite_key = key_value
        
        # Initialize bucket if new key
        if composite_key not in result:
            result[composite_key] = {
                "group_value": key_value,
                "time_period": time_key if time_granularity else None,
                "count": 0,
                "total_units": 0,
                "total_sales": 0.0,
                "total_price": 0.0
            }
        
        # Accumulate values
        result[composite_key]["count"] += 1
        result[composite_key]["total_units"] += item.get("units_sold", 0)
        result[composite_key]["total_sales"] += item.get("total_sales", 0.0)
        result[composite_key]["total_price"] += item.get("unit_price", 0.0)
    
    # Calculate averages
    for k in result:
        r = result[k]
        r["avg_unit_price"] = r["total_price"] / r["count"] if r["count"] else None
        r["avg_units_per_txn"] = r["total_units"] / r["count"] if r["count"] else None
    
    return result


def summarize_to_dataframe(
    data: List[Dict[str, Any]],
    group_key: str,
    time_granularity: Optional[TimeGranularity] = None
):
    """
    Convenience function that returns summarized data as a pandas DataFrame.
    
    Args:
        data: List of sales transaction dictionaries
        group_key: Field to group by
        time_granularity: Optional time aggregation level
        
    Returns:
        pandas DataFrame with summary statistics
    """
    import pandas as pd
    
    summary = summarize_sales(data, group_key, time_granularity)
    
    if not summary:
        return pd.DataFrame()
    
    # Convert to DataFrame
    df = pd.DataFrame.from_dict(summary, orient="index")
    df.index.name = "key"
    df = df.reset_index()
    
    # Sort by group value and time period
    sort_cols = ["group_value"]
    if time_granularity:
        sort_cols.append("time_period")
    df = df.sort_values(sort_cols).reset_index(drop=True)
    
    return df


def load_sales_data(filepath: str) -> List[Dict[str, Any]]:
    """
    Load sales data from a JSON file.
    
    Args:
        filepath: Path to the JSON file
        
    Returns:
        List of sales transaction dictionaries
    """
    with open(filepath, "r") as f:
        return json.load(f)


# ============================================================================
# Example Usage and Testing
# ============================================================================

if __name__ == "__main__":
    import os
    
    # Get the data file path
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "daily_sales.json")
    
    print("Loading sales data...")
    data = load_sales_data(data_path)
    print(f"Loaded {len(data):,} transactions\n")
    
    # Example 1: Aggregate by store (no time dimension) - Original behavior
    print("=" * 60)
    print("Example 1: Aggregate by store_id (no time dimension)")
    print("=" * 60)
    store_summary = summarize_sales(data, "store_id")
    for store_id in sorted(store_summary.keys())[:5]:
        s = store_summary[store_id]
        print(f"  {store_id}: {s['count']:,} txns, ${s['total_sales']:,.2f} revenue")
    print(f"  ... and {len(store_summary) - 5} more stores\n")
    
    # Example 2: Aggregate by store and month
    print("=" * 60)
    print("Example 2: Aggregate by store_id + MONTH")
    print("=" * 60)
    monthly_summary = summarize_sales(data, "store_id", "month")
    sample_keys = [k for k in monthly_summary.keys() if k.startswith("ST-00000001")][:3]
    for key in sorted(sample_keys):
        s = monthly_summary[key]
        print(f"  {key}: {s['count']:,} txns, ${s['total_sales']:,.2f} revenue")
    print(f"  ... Total {len(monthly_summary):,} store-month combinations\n")
    
    # Example 3: Aggregate by product category and year
    print("=" * 60)
    print("Example 3: Aggregate by product_category + YEAR")
    print("=" * 60)
    yearly_cat_summary = summarize_sales(data, "product_category", "year")
    for key in sorted(yearly_cat_summary.keys())[:8]:
        s = yearly_cat_summary[key]
        print(f"  {key}: {s['count']:,} txns, ${s['total_sales']:,.2f} revenue")
    
    # Example 4: Using DataFrame output
    print("\n" + "=" * 60)
    print("Example 4: DataFrame output for store monthly revenue")
    print("=" * 60)
    df = summarize_to_dataframe(data, "store_id", "month")
    print(df.head(10).to_string(index=False))
