# ClearPeaks Retail Analytics Solution

A comprehensive retail store performance analysis and sales forecasting solution built for the ClearPeaks coding assessment.

# 🎯 Project Overview

This solution addresses all exercises in the assessment:

| Exercise | Description | Implementation |
|----------|-------------|----------------|
| 1 | Data Preprocessing | `src/preprocessing.py` - Extended `summarize_sales()` with time dimension |
| 2 | Revenue Visualization | `src/plotting.py` - Reusable plotting functions |
| 3 | Streamlit Dashboard | `src/streamlit_app.py` - Interactive analytics dashboard |
| 4 | Store Recommendation | `src/recommendation.py` - Comprehensive store analysis |
| 5 | Sales Forecasting | `src/forecasting.py` - Prophet model integration |
| 6 | API Deployment | `src/api.py` - FastAPI REST endpoints |

# 🚀 Quick Start

# 1. Install Dependencies

```bash
pip install -r requirements.txt
```

# 2. Run the Streamlit Dashboard

```bash
python -m streamlit run src/streamlit_app.py
```

The dashboard will be available at: **http://localhost:8501**

# 3. Run the Forecasting API

```bash
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
```

API documentation available at: **http://localhost:8000/docs**

# 📊 Dashboard Features

The Streamlit dashboard includes two main pages:

# Store Analysis Page
- Executive summary with key metrics
- Store performance rankings (bar chart + data table)
- Monthly revenue trends (interactive line chart)
- Deep dive analysis for individual stores
- Year-over-year growth heatmap
- Revenue vs Consistency scatter plot
- Recommendation section

# Sales Forecast Page
- Prophet model-based predictions
- Configurable forecast horizon (7-365 days)
- Interactive forecast visualization
- Confidence intervals (95%)
- Monthly forecast breakdown
- Downloadable CSV exports

# 🔮 Forecasting API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Health check with model status |
| `/forecast` | GET | Daily sales forecast |
| `/forecast/monthly` | GET | Monthly aggregated forecast |
| `/stores` | GET | Top performing stores |
| `/stores/{store_id}` | GET | Detailed store metrics |
| `/data/summary` | GET | Sales data statistics |

# Example API Usage

```bash
# Get 30-day forecast
curl "http://localhost:8000/forecast?periods=30"

# Get top 10 stores
curl "http://localhost:8000/stores?top_n=10"

# Get monthly forecast
curl "http://localhost:8000/forecast/monthly?periods=90"
```

# 📁 Project Structure

```
ClearPeaks/
├── daily_sales.json       # Sales data (2019-2025)
├── model.pkl              # Pre-trained Prophet model
├── requirements.txt       # Python dependencies
├── pyproject.toml         # Project configuration
├── README.md              # This file
└── src/
    ├── __init__.py        # Package initialization
    ├── preprocessing.py   # Exercise 1: Data preprocessing
    ├── plotting.py        # Exercise 2: Visualization functions
    ├── streamlit_app.py   # Exercise 3: Interactive dashboard
    ├── recommendation.py  # Exercise 4: Store recommendation
    ├── forecasting.py     # Exercise 5: Prophet forecasting
    └── api.py             # Exercise 6: FastAPI deployment
```

# 🔧 Key Dependencies

- **pandas** - Data manipulation
- **numpy** - Numerical computing
- **plotly** - Interactive visualizations
- **streamlit** - Dashboard framework
- **prophet** - Time series forecasting
- **fastapi** - REST API framework
- **uvicorn** - ASGI server

## 💡 Store Recommendation Summary

Based on comprehensive analysis of 51 physical stores (excluding e-commerce):

**Recommended Foundation Store: ST-00000011**

Key reasons:
1. **Highest Total Revenue**: $109.7M across all years
2. **Strong Consistency**: Low coefficient of variation
3. **Sustained Performance**: Consistent top performer
4. **Balanced Product Mix**: Diverse category sales

## 📈 Forecast Model Details

The pre-trained Prophet model includes:
- **Yearly seasonality**: Captures annual patterns
- **Weekly seasonality**: Day-of-week effects
- **Trend component**: Long-term growth trajectory
- **95% confidence intervals**: Uncertainty quantification

## 🧪 Running Tests

```bash
# Test preprocessing module
python src/preprocessing.py

# Test forecasting module  
python src/forecasting.py

# Test recommendation analysis
python src/recommendation.py
```

## 📝 Notes

- Data spans from 2019-01-01 to 2025-01-01
- 51 physical stores + 1 e-commerce channel
- Prophet model trained on aggregated daily sales
- All monetary values in USD

---

*Built for ClearPeaks Technical Assessment*
