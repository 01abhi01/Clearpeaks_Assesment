# ClearPeaks Retail Analytics Package
"""
Retail store performance analysis and forecasting solution.

Modules:
- preprocessing: Data preprocessing and summarization functions
- plotting: Visualization functions for revenue trends
- recommendation: Store performance analysis and recommendations
- forecasting: Prophet-based sales forecasting
- api: FastAPI REST endpoints for forecasting service
- streamlit_app: Interactive dashboard for business analysis
"""

__version__ = "1.0.0"

from . import preprocessing
from . import plotting
from . import recommendation
from . import forecasting
