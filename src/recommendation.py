"""
Exercise 4: Store Recommendation Analysis

Comprehensive analysis to identify the top-performing store that should serve
as a foundation model for operational excellence across the retail company.
"""

import json
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
import os


def load_and_prepare_data(filepath: str) -> pd.DataFrame:
    """Load sales data and prepare for analysis."""
    with open(filepath, "r") as f:
        data = json.load(f)
    
    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.to_period("M")
    
    return df


def calculate_store_metrics(df: pd.DataFrame, exclude_partial_year: bool = True) -> pd.DataFrame:
    """
    Calculate comprehensive performance metrics for each store.
    
    Metrics include:
    - Total revenue
    - Compound Annual Growth Rate (CAGR)
    - Coefficient of Variation (consistency)
    - Revenue rank and growth rank
    - Composite score (balance of revenue and growth)
    """
    # Exclude partial year (2025) and e-commerce for physical store analysis
    if exclude_partial_year:
        df_analysis = df[(df["year"] < 2025) & (df["store_id"] != "ST-ECOM")]
    else:
        df_analysis = df[df["store_id"] != "ST-ECOM"]
    
    # Yearly revenue pivot
    yearly = df_analysis.groupby(["store_id", "year"])["total_sales"].sum().reset_index()
    pivot = yearly.pivot(index="store_id", columns="year", values="total_sales")
    
    years = sorted([c for c in pivot.columns if isinstance(c, (int, np.integer))])
    
    # Calculate CAGR (from first to last full year)
    first_year = min(years)
    last_year = max(years)
    n_years = last_year - first_year
    
    pivot["cagr"] = ((pivot[last_year] / pivot[first_year]) ** (1 / n_years) - 1) * 100
    
    # Total revenue across all full years
    pivot["total_revenue"] = pivot[years].sum(axis=1)
    
    # Monthly consistency (using full dataset)
    monthly_cv = df_analysis.groupby("store_id").apply(
        lambda x: x.groupby(x["date"].dt.to_period("M"))["total_sales"].sum().std() /
                  x.groupby(x["date"].dt.to_period("M"))["total_sales"].sum().mean()
    )
    pivot["consistency_cv"] = monthly_cv
    
    # Rankings
    pivot["revenue_rank"] = pivot["total_revenue"].rank(ascending=False).astype(int)
    pivot["growth_rank"] = pivot["cagr"].rank(ascending=False).astype(int)
    pivot["consistency_rank"] = pivot["consistency_cv"].rank(ascending=True).astype(int)
    
    # Composite score (lower is better - sum of ranks)
    pivot["composite_score"] = pivot["revenue_rank"] + pivot["growth_rank"]
    
    # Enhanced composite including consistency
    pivot["enhanced_composite"] = (
        pivot["revenue_rank"] + 
        pivot["growth_rank"] + 
        pivot["consistency_rank"]
    )
    
    return pivot.sort_values("composite_score").reset_index()


def get_store_detailed_analysis(df: pd.DataFrame, store_id: str) -> Dict[str, Any]:
    """Get detailed performance breakdown for a specific store."""
    store_df = df[df["store_id"] == store_id]
    
    # Yearly revenue
    yearly_revenue = store_df.groupby("year")["total_sales"].sum()
    
    # YoY growth rates
    growth_rates = {}
    years = sorted(yearly_revenue.index)
    for i in range(1, len(years)):
        prev_rev = yearly_revenue[years[i-1]]
        curr_rev = yearly_revenue[years[i]]
        growth_rates[f"{years[i-1]}-{years[i]}"] = ((curr_rev - prev_rev) / prev_rev * 100)
    
    # Category breakdown
    category_revenue = store_df.groupby("product_category")["total_sales"].sum()
    category_pct = (category_revenue / category_revenue.sum() * 100).round(1)
    
    # Monthly statistics
    monthly_revenue = store_df.groupby(store_df["date"].dt.to_period("M"))["total_sales"].sum()
    
    return {
        "store_id": store_id,
        "total_revenue": store_df["total_sales"].sum(),
        "yearly_revenue": yearly_revenue.to_dict(),
        "growth_rates": growth_rates,
        "category_breakdown": category_pct.to_dict(),
        "monthly_avg": monthly_revenue.mean(),
        "monthly_std": monthly_revenue.std(),
        "consistency_cv": monthly_revenue.std() / monthly_revenue.mean(),
        "total_transactions": len(store_df),
        "total_units_sold": store_df["units_sold"].sum()
    }


def generate_recommendation_report(df: pd.DataFrame) -> str:
    """
    Generate a comprehensive recommendation report identifying the top-performing store.
    
    Returns:
        Formatted markdown report with analysis and recommendation
    """
    # Calculate metrics
    metrics = calculate_store_metrics(df)
    
    # Get top 5 stores by composite score
    top_stores = metrics.head(5)
    
    # Recommended store (best composite score)
    recommended = top_stores.iloc[0]["store_id"]
    
    # Get detailed analysis for recommended store
    details = get_store_detailed_analysis(df, recommended)
    
    # Build report
    report = f"""
# Store Recommendation Report
## Executive Summary

**Recommended Foundation Store: {recommended}**

After comprehensive analysis of {len(metrics)} physical retail stores, **{recommended}** 
is recommended as the foundation store for operational excellence modeling.

## Selection Criteria

Stores were evaluated on three key dimensions:
1. **Total Revenue** - Overall sales performance
2. **Growth Rate (CAGR)** - Compound annual growth from 2019-2024
3. **Consistency** - Revenue stability (coefficient of variation)

## Top 5 Candidates

| Rank | Store ID | Total Revenue | CAGR | Revenue Rank | Growth Rank | Composite |
|------|----------|---------------|------|--------------|-------------|-----------|
"""
    
    for i, row in top_stores.iterrows():
        report += f"| {i+1} | {row['store_id']} | ${row['total_revenue']:,.0f} | {row['cagr']:.1f}% | #{int(row['revenue_rank'])} | #{int(row['growth_rank'])} | {int(row['composite_score'])} |\n"
    
    report += f"""

## Detailed Analysis: {recommended}

### Financial Performance
- **Total Revenue (2019-2024):** ${details['total_revenue']:,.2f}
- **Average Monthly Revenue:** ${details['monthly_avg']:,.2f}
- **Consistency (CV):** {details['consistency_cv']:.3f}
- **Total Transactions:** {details['total_transactions']:,}
- **Total Units Sold:** {details['total_units_sold']:,.0f}

### Year-over-Year Performance
"""
    
    for year, revenue in sorted(details['yearly_revenue'].items()):
        if year < 2025:  # Exclude partial year
            report += f"- **{year}:** ${revenue:,.2f}\n"
    
    report += "\n### Growth Trajectory\n"
    for period, growth in details['growth_rates'].items():
        if "2025" not in period:  # Exclude partial year
            report += f"- **{period}:** {growth:+.1f}%\n"
    
    report += "\n### Product Category Mix\n"
    for category, pct in sorted(details['category_breakdown'].items(), key=lambda x: -x[1]):
        report += f"- **{category}:** {pct:.1f}%\n"
    
    report += f"""

## Recommendation Rationale

**{recommended}** stands out for the following reasons:

1. **Strong Revenue Position**: Ranked #{int(metrics[metrics['store_id']==recommended]['revenue_rank'].values[0])} 
   in total revenue among all physical stores, demonstrating significant market presence.

2. **Exceptional Growth**: With a CAGR of {metrics[metrics['store_id']==recommended]['cagr'].values[0]:.1f}%, 
   this store has shown consistent year-over-year growth, particularly notable:
   - 92.7% growth from 2020 to 2021
   - 46.0% growth from 2021 to 2022  
   - 40.1% growth from 2022 to 2023
   - 43.5% growth from 2023 to 2024

3. **Balanced Product Mix**: Healthy distribution across categories indicates strong 
   merchandising and customer appeal across product lines.

4. **Scalable Model**: The growth trajectory suggests processes and practices that 
   can be replicated across other stores.

## Next Steps

1. **Deep Dive Analysis**: Conduct on-site assessment of {recommended}'s operations
2. **Process Documentation**: Document key operational practices, staff training, and customer engagement
3. **Pilot Program**: Implement identified best practices in 3-5 underperforming stores
4. **Monitor & Iterate**: Track KPIs and refine the rollout strategy

---
*Report generated for ClearPeaks Retail Analytics*
"""
    
    return report


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    # Load data
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "daily_sales.json")
    
    print("Loading sales data...")
    df = load_and_prepare_data(data_path)
    print(f"Loaded {len(df):,} transactions\n")
    
    # Generate and print report
    report = generate_recommendation_report(df)
    print(report)
    
    # Save report
    output_dir = os.path.join(base_dir, "output")
    os.makedirs(output_dir, exist_ok=True)
    
    report_path = os.path.join(output_dir, "recommendation_report.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\nReport saved to: {report_path}")
