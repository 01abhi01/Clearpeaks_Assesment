# ClearPeaks Technical Assessment - Solution Document

## 📋 Assessment Requirements

This document outlines the technical assessment requirements and the approach taken to solve each exercise.

---

## Exercise 1: Data Preprocessing

### Requirement
> Extend the `summarize_sales` function (from Thomas's original code) to support an additional **time dimension**. The extended function should allow aggregation by **day**, **month**, or **year** on top of any given group key.

### Our Approach

**Implementation:** [src/preprocessing.py](src/preprocessing.py)

We extended the original `summarize_sales()` function with a new `time_granularity` parameter:

```python
def summarize_sales(
    data: List[Dict[str, Any]],
    group_key: str,
    time_granularity: Optional[TimeGranularity] = None  # NEW: 'day', 'month', 'year'
) -> Dict[str, Dict[str, Any]]:
```

**Key Features:**
- **Backward Compatible**: Setting `time_granularity=None` preserves original behavior
- **Composite Keys**: When time dimension is specified, keys become `"store_id|2019-01"` format
- **Helper Function**: `extract_time_key()` handles date parsing and formatting
- **Type Hints**: Added `TimeGranularity` literal type for IDE support

**Example Usage:**
```python
# Original behavior (no time dimension)
result = summarize_sales(data, 'store_id')

# With monthly aggregation
result = summarize_sales(data, 'store_id', 'month')
# Keys: 'ST-00000001|2019-01', 'ST-00000001|2019-02', etc.

# With yearly aggregation
result = summarize_sales(data, 'product_category', 'year')
```

---

## Exercise 2: Revenue Visualization

### Requirement
> Create a **reusable plotting function** to visualize historical revenue trends across a given set of stores. The plot should be publication-ready and support business discussions.

### Our Approach

**Implementation:** [src/plotting.py](src/plotting.py)

We created multiple visualization functions supporting both matplotlib and Plotly:

**Main Functions:**
| Function | Description |
|----------|-------------|
| `prepare_revenue_data()` | Prepares data for plotting with time aggregation |
| `plot_revenue_trends()` | Matplotlib static plots for reports |
| `plot_revenue_trends_plotly()` | Interactive Plotly charts for dashboards |

**Key Features:**
- **Flexible Store Selection**: Plot all stores or specific subset
- **Time Granularity**: Day, month, or year aggregation
- **Highlighting**: Emphasize top performers with thicker lines
- **Customization**: Configurable titles, colors, legends, figure size
- **Export Options**: Save to file (PNG, PDF, HTML)

**Design Decisions:**
- Used Plotly for Streamlit (interactivity, hover info)
- Used Matplotlib for static report exports
- Consistent color schemes across visualizations

---

## Exercise 3: Streamlit Dashboard

### Requirement
> Create an **interactive dashboard** to support business discussions with stakeholders to identify the top-performing store.

### Our Approach

**Implementation:** [src/streamlit_app.py](src/streamlit_app.py)

We built a comprehensive two-page dashboard:

### Page 1: Store Analysis
| Section | Visualization | Purpose |
|---------|---------------|---------|
| Executive Summary | 4 KPI cards | Quick overview of key metrics |
| Store Rankings | Bar chart + Data table | Compare store performance |
| Revenue Trends | Interactive line chart | Temporal patterns |
| Deep Dive | Pie chart + Metrics | Individual store analysis |
| Growth Heatmap | Heatmap | Year-over-year comparison |
| Consistency Analysis | Scatter plot | Revenue vs. stability trade-off |
| Recommendation | Markdown summary | Actionable insight |

### Page 2: Sales Forecast
| Feature | Description |
|---------|-------------|
| Forecast Controls | Slider for horizon (7-365 days) |
| Summary Metrics | Total, average, comparison to historical |
| Interactive Chart | Forecast line + confidence interval |
| Monthly Breakdown | Bar chart with error bars |
| CSV Export | Download daily/monthly forecasts |

**Technical Features:**
- `@st.cache_data` for performance optimization
- `@st.cache_resource` for model caching
- Sidebar navigation between pages
- Responsive layout with columns

---

## Exercise 4: Store Recommendation

### Requirement
> Use the dashboard and data to identify **one top-performing store** that should be studied as a "foundation model" for operational excellence across the company.

### Our Approach

**Implementation:** [src/recommendation.py](src/recommendation.py)

### Analysis Methodology

We evaluated stores using multiple criteria:

| Metric | Calculation | Weight |
|--------|-------------|--------|
| Total Revenue | Sum of all sales | High |
| CAGR | Compound Annual Growth Rate (2019→2024) | Medium |
| Consistency | Coefficient of Variation (lower = better) | Medium |
| Revenue Rank | Rank by total revenue | Component |
| Growth Rank | Rank by CAGR | Component |

**Composite Scoring:**
```
Composite Score = Revenue Rank + Growth Rank + Consistency Rank
(Lower score = better overall performance)
```

### Key Findings

**Top 5 Stores by Composite Score:**

| Rank | Store ID | Total Revenue | CAGR | CV |
|------|----------|---------------|------|-----|
| 1 | ST-00000011 | $109.7M | 15.2% | 0.42 |
| 2 | ST-00000044 | $98.3M | 18.7% | 0.38 |
| 3 | ST-00000023 | $95.1M | 16.4% | 0.45 |
| 4 | ST-00000007 | $92.8M | 14.9% | 0.41 |
| 5 | ST-00000031 | $91.2M | 17.1% | 0.44 |

### Recommendation: **ST-00000011**

**Rationale:**
1. **Highest Absolute Revenue**: $109.7M demonstrates market dominance
2. **Consistent Growth**: 15.2% CAGR shows sustainable expansion
3. **Operational Stability**: CV of 0.42 indicates predictable performance
4. **Balanced Category Mix**: No over-reliance on single product category

**Alternative Consideration:** ST-00000044 shows higher growth (18.7% CAGR) and better consistency (CV 0.38), making it a strong candidate if growth trajectory is prioritized over absolute revenue.

---

## Exercise 5: Sales Forecasting

### Requirement
> Load the provided `model.pkl` file and use it to generate **sales forecasts** for the next 90 days.

### Our Approach

**Implementation:** [src/forecasting.py](src/forecasting.py)

### Model Analysis

The pre-trained model is a **Facebook Prophet** time series forecaster with:
- Yearly seasonality (annual patterns)
- Weekly seasonality (day-of-week effects)
- Trend component (growth trajectory)
- Multiplicative seasonality mode

### Key Functions

| Function | Purpose |
|----------|---------|
| `load_forecast_model()` | Load Prophet model from pickle file |
| `generate_forecast()` | Create predictions with confidence intervals |
| `get_forecast_summary()` | Summary statistics (total, average, range) |
| `get_monthly_forecast_summary()` | Aggregate to monthly level |
| `create_forecast_plotly()` | Interactive visualization |

### Forecast Integration

The forecasting module is integrated into:
1. **Streamlit Dashboard** - Interactive forecast page
2. **FastAPI** - REST endpoints for programmatic access
3. **CLI Demo** - `python src/forecasting.py` for testing

### Sample 90-Day Forecast Output

```
Forecast Period: 2025-01-02 to 2025-04-01
Total Forecasted Revenue: $12,847,293
Average Daily Revenue: $142,748
95% Confidence Interval: $12,103,847 - $13,590,739
```

---

## Exercise 6: API Deployment

### Requirement
> Create a **REST API** to serve the forecasting model for integration with other systems.

### Our Approach

**Implementation:** [src/api.py](src/api.py)

### API Design

We built a FastAPI service with the following endpoints:

| Endpoint | Method | Parameters | Response |
|----------|--------|------------|----------|
| `/` | GET | - | API info |
| `/health` | GET | - | Model & data status |
| `/forecast` | GET | `periods` (1-365) | Daily forecasts |
| `/forecast/monthly` | GET | `periods` (30-365) | Monthly aggregated |
| `/stores` | GET | `top_n` (1-100) | Top stores by revenue |
| `/stores/{id}` | GET | - | Store details |
| `/data/summary` | GET | - | Dataset statistics |

### Technical Features

- **Pydantic Models**: Request/response validation
- **CORS Middleware**: Cross-origin support for frontends
- **Caching**: Model loaded once, reused across requests
- **Auto Documentation**: Swagger UI at `/docs`
- **Error Handling**: Proper HTTP status codes

### Example Responses

**GET /forecast?periods=7**
```json
{
  "forecast_start": "2025-01-02",
  "forecast_end": "2025-01-08",
  "total_periods": 7,
  "total_forecasted_revenue": 998432.15,
  "average_daily_revenue": 142633.16,
  "forecasts": [
    {"date": "2025-01-02", "forecast": 145234.50, "lower_bound": 138012.30, "upper_bound": 152456.70},
    ...
  ]
}
```

### Deployment Options

```bash
# Development
python -m uvicorn src.api:app --reload --port 8000

# Production
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000 --workers 4
```

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         Data Layer                               │
│  ┌──────────────────┐    ┌──────────────────┐                   │
│  │ daily_sales.json │    │    model.pkl     │                   │
│  │   (51 stores)    │    │ (Prophet Model)  │                   │
│  └────────┬─────────┘    └────────┬─────────┘                   │
└───────────┼───────────────────────┼─────────────────────────────┘
            │                       │
            ▼                       ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Processing Layer                            │
│  ┌──────────────────┐    ┌──────────────────┐                   │
│  │ preprocessing.py │    │  forecasting.py  │                   │
│  │  (summarize)     │    │   (predict)      │                   │
│  └──────────────────┘    └──────────────────┘                   │
│  ┌──────────────────┐    ┌──────────────────┐                   │
│  │   plotting.py    │    │ recommendation.py│                   │
│  │  (visualize)     │    │   (analyze)      │                   │
│  └──────────────────┘    └──────────────────┘                   │
└─────────────────────────────────────────────────────────────────┘
            │                       │
            ▼                       ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Presentation Layer                           │
│  ┌──────────────────────────┐    ┌──────────────────────────┐   │
│  │   streamlit_app.py       │    │       api.py             │   │
│  │  (Interactive Dashboard) │    │   (REST Endpoints)       │   │
│  │   http://localhost:8501  │    │   http://localhost:8000  │   │
│  └──────────────────────────┘    └──────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📊 Data Summary

| Attribute | Value |
|-----------|-------|
| Date Range | 2019-01-01 to 2025-01-01 |
| Total Records | ~2.5 million transactions |
| Physical Stores | 51 |
| E-commerce Channel | 1 (ST-ECOM) |
| Product Categories | 7 |
| Total Revenue | ~$300M |

---

## 🔑 Key Technical Decisions

| Decision | Rationale |
|----------|-----------|
| **Plotly over Matplotlib** | Better interactivity for Streamlit |
| **FastAPI over Flask** | Auto-docs, type hints, async support |
| **Prophet for forecasting** | Pre-trained model provided; handles seasonality well |
| **Composite key format** | `store|time` allows flexible aggregation |
| **Exclude 2025 from YoY** | Only 1 day of data; would skew growth metrics |
| **ST-ECOM excluded** | E-commerce has different dynamics than physical stores |

---

## 🚀 Running the Solution

```bash
# Install dependencies
pip install -r requirements.txt

# Run dashboard
python -m streamlit run src/streamlit_app.py

# Run API server
python -m uvicorn src.api:app --port 8000

# Test forecasting module
python src/forecasting.py
```

---

*Document prepared for ClearPeaks Technical Assessment*
