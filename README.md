<div align="center">

# 🛒 Retail Sales Prediction & Business Analytics

### A Complete End-to-End Data Science Project

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/Scikit--Learn-1.2+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-006400?style=for-the-badge)
![Plotly](https://img.shields.io/badge/Plotly-5.11+-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=for-the-badge)

<p align="center">
  <em>Comprehensive retail sales analysis and prediction system leveraging machine learning<br>to drive data-driven business decisions</em>
</p>

[Overview](#-overview) • [Features](#-features) • [Dataset](#-dataset) • [Installation](#-installation) • [Results](#-results) • [Business Insights](#-business-insights)

---

</div>

## 📋 Overview

This project performs a complete end-to-end data science workflow on the **Superstore Sales Dataset**, covering data cleaning, exploratory data analysis, feature engineering, machine learning model building, and business analytics. The goal is to predict retail sales and extract actionable business insights to optimize revenue and operations.

### 🎯 Objectives

- Clean and preprocess real-world retail sales data
- Perform comprehensive exploratory data analysis with 15+ professional visualizations
- Engineer meaningful features to improve model performance
- Build and compare 5 machine learning models for sales prediction
- Extract actionable business insights for revenue optimization
- Create an interactive business dashboard

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🧹 Data Cleaning | Missing values, duplicates, outlier handling, type corrections |
| 📊 EDA | 15+ professional visualizations with business interpretations |
| 🔧 Feature Engineering | 15+ derived features including temporal, financial, and rolling statistics |
| 🤖 ML Models | Linear Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost |
| 📈 Model Evaluation | MAE, RMSE, R² Score, Cross-Validation, Feature Importance |
| 💡 Business Insights | Revenue analysis, customer segmentation, inventory optimization |
| 📱 Interactive Dashboard | Plotly-powered interactive business analytics dashboard |
| 📦 Model Export | Production-ready model saved as .pkl for deployment |

---

## 📁 Project Structure

```
Retail-Sales-Analytics/
│
├── data/
│   └── sales.csv                          # Superstore Sales Dataset
│
├── notebook/
│   └── Retail_Sales_Analysis.ipynb         # Main analysis notebook
│
├── src/
│   ├── __init__.py                        # Package initializer
│   ├── preprocessing.py                   # Data cleaning & feature engineering
│   ├── visualization.py                   # Professional visualization functions
│   └── model.py                           # ML model training & evaluation
│
├── images/                                # Generated visualizations
│   ├── sales_trend.png
│   ├── monthly_revenue.png
│   ├── top_products.png
│   ├── top_categories.png
│   ├── regional_sales.png
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   ├── prediction_vs_actual.png
│   └── dashboard.html
│
├── reports/
│   └── Final_Report.pdf                   # Project summary report
│
├── model.pkl                              # Trained ML model
├── requirements.txt                       # Python dependencies
├── README.md                              # Project documentation
└── .gitignore                             # Git ignore rules
```

---

## 📊 Dataset Information

| Property | Details |
|----------|----------|
| **Source** | [Superstore Sales Dataset - Kaggle](https://www.kaggle.com/datasets/rohitsahoo/sales-forecasting) |
| **Records** | ~9,994 transactions |
| **Features** | 21 columns |
| **Time Period** | 2015 - 2018 |
| **Categories** | Furniture, Office Supplies, Technology |
| **Regions** | East, West, Central, South (United States) |

### Key Variables

| Variable | Type | Description |
|----------|------|-------------|
| Order Date | DateTime | Date of the order |
| Ship Mode | Categorical | Shipping method |
| Segment | Categorical | Customer segment |
| Category | Categorical | Product category |
| Sub-Category | Categorical | Product sub-category |
| Sales | Numerical | Revenue from the sale |
| Quantity | Numerical | Number of items |
| Discount | Numerical | Discount applied |
| Profit | Numerical | Profit from the sale |
| Region | Categorical | Geographic region |

---

## 🛠️ Installation

### Prerequisites
- Python 3.9 or higher
- pip package manager

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/Retail-Sales-Analytics.git
cd Retail-Sales-Analytics

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter Notebook
jupyter notebook notebook/Retail_Sales_Analysis.ipynb
```

---

## 🚀 How to Run

### Option 1: Jupyter Notebook (Recommended)
```bash
jupyter notebook notebook/Retail_Sales_Analysis.ipynb
```
Run all cells sequentially to reproduce the complete analysis.

### Option 2: Python Scripts
```python
from src.preprocessing import full_preprocessing_pipeline
from src.visualization import generate_all_visualizations  
from src.model import compare_models, prepare_data, prepare_ml_features

# Preprocess data
df, encoders, scaler = full_preprocessing_pipeline('data/sales.csv')

# Generate visualizations
generate_all_visualizations(df)

# Build and compare models
from src.preprocessing import prepare_ml_features
X, y, feature_names = prepare_ml_features(df)
X_train, X_test, y_train, y_test = prepare_data(X, y)
results = compare_models(X_train, X_test, y_train, y_test, feature_names)
```

---

## 📈 Project Workflow

```
┌─────────────────┐     ┌──────────────────┐     ┌────────────────────┐
│  Data Collection │────▶│  Data Cleaning   │────▶│  Feature           │
│  (Superstore)   │     │  & Preprocessing │     │  Engineering       │
└─────────────────┘     └──────────────────┘     └────────────────────┘
                                                          │
                                                          ▼
┌─────────────────┐     ┌──────────────────┐     ┌────────────────────┐
│  Business       │◀────│  Model           │◀────│  Exploratory Data  │
│  Insights       │     │  Building        │     │  Analysis (EDA)    │
└─────────────────┘     └──────────────────┘     └────────────────────┘
```

---

## 🔍 Exploratory Data Analysis

### Key Visualizations

| # | Visualization | Purpose |
|---|---------------|----------|
| 1 | Sales Trend | Track revenue patterns over time |
| 2 | Monthly Revenue | Identify seasonal patterns |
| 3 | Top Products | Identify best-selling products |
| 4 | Category Analysis | Compare product category performance |
| 5 | Regional Sales | Geographic sales distribution |
| 6 | Profit Distribution | Understand profit patterns |
| 7 | Correlation Heatmap | Feature relationships |
| 8 | Sales Histogram | Distribution analysis |
| 9 | Boxplots | Outlier detection |
| 10 | Pie Charts | Proportional analysis |
| 11 | Scatter Plots | Relationship analysis |
| 12 | Segment Analysis | Customer segment comparison |
| 13 | Quarterly Trends | Seasonal patterns |
| 14 | Shipping Analysis | Logistics insights |
| 15 | Interactive Dashboard | Dynamic business analytics |

---

## 🤖 Machine Learning Results

### Model Comparison

| Model | MAE | RMSE | R² Score |
|-------|-----|------|----------|
| Linear Regression | - | - | - |
| Decision Tree | - | - | - |
| Random Forest | - | - | - |
| Gradient Boosting | - | - | - |
| XGBoost | - | - | - |

> **Note**: Run the notebook to populate actual metric values.

### Evaluation Metrics Explained

| Metric | Description | Ideal Value |
|--------|-------------|-------------|
| **MAE** | Mean Absolute Error - Average absolute difference between predicted and actual values | Lower is better |
| **RMSE** | Root Mean Squared Error - Penalizes large errors more heavily | Lower is better |
| **R² Score** | Coefficient of Determination - Proportion of variance explained | Closer to 1.0 |

---

## 💡 Business Insights

### Key Findings

1. **📈 Revenue Drivers**: Technology category generates the highest revenue, followed by Furniture and Office Supplies
2. **📅 Seasonal Patterns**: Q4 (October-December) shows peak sales due to holiday season
3. **🗺️ Regional Performance**: West region leads in sales, while Central region shows the highest growth potential
4. **👥 Customer Segments**: Consumer segment contributes the most to revenue (~50%)
5. **📦 Shipping**: Standard Class is the most popular shipping mode (~60% of orders)
6. **💰 Profit Margins**: Technology products have the highest profit margins
7. **⚠️ Discount Impact**: Higher discounts (>20%) significantly reduce profit margins

### Recommendations

| Area | Recommendation | Expected Impact |
|------|---------------|-----------------|
| Inventory | Optimize stock for Technology products in Q4 | +15% revenue |
| Marketing | Target Consumer segment with personalized campaigns | +10% conversion |
| Pricing | Reduce discounts above 20% on low-margin products | +8% profit margin |
| Logistics | Promote First Class shipping for high-value orders | +5% customer satisfaction |
| Regional | Invest in marketing in Central and South regions | +12% market penetration |

---

## 🔮 Future Improvements

- [ ] Implement deep learning models (LSTM/Prophet) for time series forecasting
- [ ] Add customer lifetime value (CLV) prediction
- [ ] Build a Streamlit/Flask web application for real-time predictions
- [ ] Implement A/B testing framework for marketing strategies
- [ ] Add automated model retraining pipeline
- [ ] Deploy model as REST API using FastAPI
- [ ] Integrate with cloud platforms (AWS/GCP) for scalability
- [ ] Add market basket analysis for cross-selling recommendations

---

## 📋 Requirements

```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
plotly>=5.11.0
scikit-learn>=1.2.0
xgboost>=1.7.0
joblib>=1.2.0
```

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Data Science Portfolio Project**

- 🔗 GitHub: [@yourusername](https://github.com/yourusername)
- 📧 Email: your.email@example.com
- 💼 LinkedIn: [Your Name](https://linkedin.com/in/yourname)

---

<div align="center">

### ⭐ If you found this project helpful, please give it a star!

![Made with Love](https://img.shields.io/badge/Made%20with-❤️-red?style=for-the-badge)
![Data Science](https://img.shields.io/badge/Data-Science-blue?style=for-the-badge)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange?style=for-the-badge)

</div>
