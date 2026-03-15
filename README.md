## Financial Performance Analysis & Forecasting

This mini-project implements the portfolio of work you described:

- **Analyze financial datasets** with Python (`pandas`, `numpy`) to identify revenue, expense, profit, and ROI trends.
- **Build time-series forecasting models** (SARIMAX) to predict future revenue.
- **Create visual dashboards** using `matplotlib` (saved as PNG charts).
- **Improve decision-making** by automatically highlighting high-ROI categories.

It also includes a **Financial Risk Analytics & Credit Scoring** module (see below).

### 1. Setup

From the project folder:

```bash
cd financial_performance
python -m venv .venv
.venv\Scripts\activate  # on Windows PowerShell
pip install -r requirements.txt
```

### 2. Data

- **Input file**: `data_sample.csv`
  - Columns: `date`, `category`, `revenue`, `expense`
  - You can replace this with your own data as long as the columns stay the same.

### 3. Run the analysis

```bash
python financial_analysis.py
```

What it does:

- **Loads and cleans data**, computing ROI per row.
- **Aggregates monthly performance** and **by-category ROI**.
- **Prints top categories by ROI** to the terminal.
- **Generates visualizations** into an `outputs` folder:
  - `revenue_expense_trend.png`
  - `profit_trend.png`
  - `roi_by_category.png`
  - `revenue_forecast.png`
- **Forecasts revenue** for the next 6 months and saves:
  - `outputs/revenue_forecast.csv`

### 4. Financial Risk Analytics & Credit Scoring

This part of the project implements the credit scoring system you described:

- **Data cleaning & feature engineering** on customer/loan data using `pandas`, `numpy`.
- **Models**: Logistic Regression and Random Forest to classify high-risk (default) customers.
- **Risk analytics dashboards** with `matplotlib`/`seaborn`:
  - Default vs non-default counts.
  - Credit score distribution by default.
  - Debt-to-income vs default.
- **Insights**: model metrics (classification report, ROC AUC, confusion matrices, ROC curves) to support risk management and lending decisions.

#### a. Data

- **Input file**: `data_credit_sample.csv`
  - Columns: `customer_id`, `income`, `age`, `loan_amount`, `loan_term_months`, `interest_rate`, `existing_debt`, `credit_score`, `late_payments`, `default`.
  - You can replace this with your own loan book / customer data, keeping the same column names.

#### b. Run the credit risk module

From the project folder (after installing requirements as above):

```bash
python credit_risk_analytics.py
```

What it does:

- Builds engineered features:
  - `debt_to_income`
  - `monthly_installment`
- Trains and evaluates:
  - **Logistic Regression**
  - **Random Forest**
- Prints **classification reports** and **ROC AUC** for both models.
- Saves visualizations into `outputs_credit`:
  - `<model>_confusion_matrix.png`
  - `<model>_roc_curve.png`
  - `default_distribution.png`
  - `credit_score_risk_distribution.png`
  - `dti_by_default.png`
- Writes `model_comparison.csv` with ROC AUC per model.

### 5. Customizing for your own use

- Replace `data_sample.csv` and/or `data_credit_sample.csv` with your real data.
- Adjust the forecast horizon, model hyperparameters, and engineered features to match your business context.
- Extend plots to include portfolio exposure by segment, PD bands, etc., for richer risk reporting.

