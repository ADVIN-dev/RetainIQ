
# RetainIQ — Customer Retention Intelligence

A machine learning and business decision-support system that identifies customers at risk of churn and optimizes retention campaign profitability under budget constraints.

Developed by **Aditya Raj** as part of a Data Scientist Internship Assignment.

## Business Problem

Traditional retention campaigns prioritize customers with the highest probability of churn. However, targeting high-risk customers does not necessarily maximize profitability.

RetainIQ combines churn probability, customer spending potential, retention costs, gross margins and campaign success assumptions to identify financially valuable retention opportunities.

## Live Application

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://retainiq-advin.streamlit.app/)

**Live Demo:** https://retainiq-advin.streamlit.app/

Explore customer churn predictions, compare retention strategies,
simulate campaign profitability, and export optimized customer
targeting lists through the interactive dashboard.

## Dataset

- Source: UCI Online Retail II
- Domain: E-commerce transactions
- Period: 2009–2011
- Prediction horizon: 90 days
- Validation strategy: Expanding-window temporal backtesting

Dataset:
https://archive.ics.uci.edu/dataset/502/online+retail+ii

## Project Features

- Transaction cleaning and revenue reconciliation
- Customer-level feature engineering
- RFM-based customer profiling
- Seasonal purchasing analysis
- Leakage-safe churn prediction
- Temporal model validation
- Probability calibration evaluation
- Budget-constrained retention optimization
- Campaign sensitivity analysis
- Interactive Streamlit dashboard
- Downloadable campaign target lists

## Machine Learning Models

Two models are evaluated:

1. Recency Baseline
2. Logistic Regression

### Average Backtesting Performance

| Metric | Recency Baseline | Logistic Regression |
|---|---:|---:|
| PR-AUC | 0.6632 | 0.7180 |
| Average Precision | 0.6044 | 0.7183 |
| ROC-AUC | 0.6591 | 0.7572 |
| Brier Score | 0.2434 | 0.2010 |

Logistic Regression outperformed the recency baseline across all four average evaluation metrics.

## Retention Targeting Policies

- Policy A: Recency-based heuristic
- Policy B: Churn probability-based targeting
- Policy C: Expected-value-based targeting

Policy C prioritizes customers with positive expected financial value while respecting campaign budget constraints.

## Expected Value Formula

Expected Net Value =

Churn Probability × Expected Spending × Gross Margin × Retention Save Rate − Retention Cost

## Business Results

Final historical test window: September 2011.

### Campaign Assumptions

- Targeting budget: 10%
- Retention cost: $15 per customer
- Gross margin: 30%
- Retention save rate: 25%
- Illustrative GBP-to-USD conversion: 1.60

### Policy Comparison

| Policy | Targeted Customers | Simulated Net Profit | Simulated ROI |
|---|---:|---:|---:|
| Heuristic | 277 | -$4,155.00 | -100.00% |
| Churn-only | 277 | -$3,142.23 | -75.63% |
| Expected Value | 277 | $9,041.19 | 217.60% |

The expected-value policy achieved positive simulated profitability across all three historical test windows, with a combined simulated net profit of $31,354.40.

These results represent historical simulations under specified assumptions, not realized campaign profits.

## Interactive Dashboard

The Streamlit application provides:

- Adjustable campaign budget
- Adjustable retention cost
- Gross margin and save-rate controls
- Financial performance indicators
- Retention policy comparison
- Individual customer intelligence
- Customer targeting recommendations
- Campaign CSV export

## Project Structure

    RetainIQ/
    ├── app/
    │   └── app.py
    ├── data/
    │   ├── raw/
    │   └── processed/
    ├── models/
    ├── outputs/
    │   └── figures/
    ├── src/
    │   ├── download_data.py
    │   ├── inspect_data.py
    │   ├── clean_data.py
    │   ├── build_features.py
    │   ├── backtest.py
    │   ├── train_model.py
    │   └── targeting.py
    ├── tests/
    │   └── test_leakage.py
    ├── .streamlit/
    │   └── config.toml
    ├── .gitignore
    ├── requirements.txt
    ├── run_pipeline.py
    └── README.md

## Installation

Python 3.13 is recommended to match the development environment.

Create a virtual environment:

    python -m venv .venv

Activate on Windows:

    .venv\Scripts\activate

Activate on Linux or macOS:

    source .venv/bin/activate

Install dependencies:

    python -m pip install -r requirements.txt

## Reproduce the Pipeline

    python -m src.download_data
    python -m src.inspect_data
    python -m src.clean_data
    python -m src.build_features
    python -m src.backtest
    python -m src.train_model
    python -m src.targeting

## Run the Dashboard

    python -m streamlit run app/app.py

The application uses precomputed out-of-time predictions.

## Testing and Validation

Run automated tests:

    python -m pytest tests/ -v

All eight leakage prevention tests passed in the development environment.

Validation covers:

- Future transaction leakage
- Late cancellation leakage
- Churn label correctness
- Feature timestamps
- Non-overlapping prediction horizons
- Temporal train-test separation
- Target and identifier exclusion
- Cutoff and horizon boundaries

## Limitations

- Retention save rates are assumed rather than experimentally measured.
- Historical spending is used as a proxy for future customer spending.
- Financial results are simulated and depend on campaign assumptions.
- Currency conversion is illustrative.
- Churn is defined as inactivity within a 90-day prediction horizon.
- Historical retail behavior may not represent current customer behavior.
- A controlled A/B test is required before production campaign deployment.

## Business Recommendation

The expected-value targeting policy is recommended under the evaluated assumptions because it incorporates both predicted churn probability and customer spending potential.

Before production deployment, the business should validate retention effectiveness through controlled experiments and improve future spending estimation.

## Technologies Used

Python, Pandas, NumPy, Scikit-learn, SciPy, Matplotlib, Streamlit, Joblib, Pytest and Git.

## Author

**Aditya Raj**

B.Tech — Information Technology

GitHub: https://github.com/ADVIN-dev
