from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from financial_analysis import (
    load_data as load_perf_data,
    summarize_performance,
    forecast_revenue,
)
from credit_risk_analytics import (
    load_data as load_credit_data,
    build_features,
    train_models,
)


BASE_DIR = Path(__file__).resolve().parent


st.set_page_config(
    page_title="Financial Performance & Credit Risk Dashboard",
    layout="wide",
)

st.title("Financial Performance & Credit Risk Dashboard")


tab_perf, tab_risk = st.tabs(["📈 Performance & Forecasting", "⚠️ Credit Risk & Scoring"])


with tab_perf:
    st.header("Financial Performance & Forecasting")

    try:
        df_perf = load_perf_data()
    except FileNotFoundError as e:
        st.error(str(e))
        df_perf = None

    if df_perf is not None:
        monthly, by_category = summarize_performance(df_perf)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Revenue & Expense Over Time")
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(monthly["date"], monthly["revenue"], label="Revenue", marker="o")
            ax.plot(monthly["date"], monthly["expense"], label="Expense", marker="o")
            ax.set_xlabel("Date")
            ax.set_ylabel("Amount")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

        with col2:
            st.subheader("Profit & Rolling Average")
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(monthly["date"], monthly["profit"], label="Profit", marker="o", color="green")
            rolling = monthly["profit"].rolling(window=3, min_periods=1).mean()
            ax.plot(monthly["date"], rolling, label="Profit (3M Rolling Avg)", color="orange")
            ax.set_xlabel("Date")
            ax.set_ylabel("Amount")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

        fig, ax = plt.subplots(figsize=(6, 4))
        idx = range(len(by_category))
        ax.bar(idx, by_category["roi"], color="teal")
        ax.set_xticks(list(idx))
        ax.set_xticklabels(by_category.index, rotation=30)
        ax.set_ylabel("ROI (Profit / Expense)")
        ax.grid(True, axis="y", alpha=0.3)
        st.pyplot(fig)

        periods = st.slider("Forecast horizon (months)", min_value=3, max_value=12, value=6)
        forecast_df = forecast_revenue(monthly, periods=periods)

        fig, ax = plt.subplots(figsize=(8, 4))
        series = monthly.set_index("date")["revenue"]
        ax.plot(series.index, series.values, label="Historical Revenue", marker="o")
        ax.plot(forecast_df["date"], forecast_df["forecast_revenue"], label="Forecast Revenue", marker="o", linestyle="--")
        ax.set_xlabel("Date")
        ax.set_ylabel("Revenue")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)


with tab_risk:
    st.header("Credit Risk & Scoring")

    try:
        df_credit = load_credit_data()
    except FileNotFoundError as e:
        st.error(str(e))
        df_credit = None

    if df_credit is not None:
        X, y = build_features(df_credit)

        st.subheader("Train/Test Models")
        if st.button("Train Models"):
            with st.spinner("Training Logistic Regression & Random Forest..."):
                log_reg, rf, comparison = train_models(X, y)

            st.success("Training complete.")

            st.subheader("Model Comparison (ROC AUC)")
            st.dataframe(comparison)

            st.markdown(
                """
The training script also writes:
- Confusion matrices and ROC curves to `outputs_credit/`
- `model_comparison.csv` with ROC AUC per model
"""
            )

        st.subheader("Portfolio Risk Distributions")
        # Rebuild engineered features for plotting
        X_feats, _ = build_features(df_credit)
        df_plot = df_credit.copy()
        df_plot["debt_to_income"] = X_feats["debt_to_income"]

        col1, col2 = st.columns(2)

        with col1:
            st.caption("Default vs Non-default Count")
            fig, ax = plt.subplots(figsize=(4, 3))
            df_plot["default"].value_counts().sort_index().plot(
                kind="bar", ax=ax, color=["steelblue", "salmon"]
            )
            ax.set_xlabel("Default (1 = Yes)")
            ax.set_ylabel("Count")
            st.pyplot(fig)

        with col2:
            st.caption("Credit Score Distribution by Default")
            fig, ax = plt.subplots(figsize=(4, 3))
            for d_val, grp in df_plot.groupby("default"):
                ax.hist(
                    grp["credit_score"],
                    bins=8,
                    alpha=0.5,
                    label=f"Default={d_val}",
                )
            ax.set_xlabel("Credit Score")
            ax.set_ylabel("Count")
            ax.legend()
            st.pyplot(fig)

        st.caption("Debt-to-Income by Default")
        fig, ax = plt.subplots(figsize=(4, 3))
        df_plot.boxplot(column="debt_to_income", by="default", ax=ax)
        ax.set_title("Debt-to-Income vs Default")
        ax.set_xlabel("Default")
        ax.set_ylabel("Debt-to-Income")
        plt.suptitle("")
        st.pyplot(fig)

