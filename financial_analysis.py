import os
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data_sample.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Data file not found at {path}")

    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date")
    df["roi"] = (df["revenue"] - df["expense"]) / df["expense"]
    return df


def summarize_performance(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    monthly = (
        df.groupby("date", as_index=False)[["revenue", "expense"]]
        .sum()
        .assign(profit=lambda d: d["revenue"] - d["expense"])
    )

    by_category = (
        df.groupby("category")[["revenue", "expense"]]
        .sum()
        .assign(
            profit=lambda d: d["revenue"] - d["expense"],
            roi=lambda d: (d["revenue"] - d["expense"]) / d["expense"],
        )
        .sort_values("roi", ascending=False)
    )

    return monthly, by_category


def plot_trends(monthly: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.plot(monthly["date"], monthly["revenue"], label="Revenue", marker="o")
    plt.plot(monthly["date"], monthly["expense"], label="Expense", marker="o")
    plt.title("Monthly Revenue and Expense")
    plt.xlabel("Date")
    plt.ylabel("Amount")
    plt.legend()
    plt.tight_layout()
    plt.grid(True, alpha=0.3)
    plt.savefig(OUTPUT_DIR / "revenue_expense_trend.png")
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(monthly["date"], monthly["profit"], label="Profit", color="green", marker="o")
    rolling = monthly["profit"].rolling(window=3, min_periods=1).mean()
    plt.plot(monthly["date"], rolling, label="Profit (3M Rolling Avg)", color="orange")
    plt.title("Monthly Profit and Rolling Average")
    plt.xlabel("Date")
    plt.ylabel("Amount")
    plt.legend()
    plt.tight_layout()
    plt.grid(True, alpha=0.3)
    plt.savefig(OUTPUT_DIR / "profit_trend.png")
    plt.close()


def plot_roi_by_category(by_category: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    plt.figure(figsize=(8, 5))
    idx = np.arange(len(by_category))
    plt.bar(idx, by_category["roi"], color="teal")
    plt.xticks(idx, by_category.index, rotation=30)
    plt.title("ROI by Category")
    plt.xlabel("Category")
    plt.ylabel("ROI (Profit / Expense)")
    plt.tight_layout()
    plt.grid(True, axis="y", alpha=0.3)
    plt.savefig(OUTPUT_DIR / "roi_by_category.png")
    plt.close()


def forecast_revenue(monthly: pd.DataFrame, periods: int = 6) -> pd.DataFrame:
    series = monthly.set_index("date")["revenue"]

    # Simple SARIMAX model; for real data you would tune this.
    model = SARIMAX(series, order=(1, 1, 1), seasonal_order=(0, 0, 0, 0))
    fitted = model.fit(disp=False)

    forecast = fitted.get_forecast(steps=periods)
    forecast_index = pd.date_range(start=series.index[-1] + pd.offsets.MonthBegin(1), periods=periods, freq="MS")

    forecast_df = pd.DataFrame(
        {
            "date": forecast_index,
            "forecast_revenue": forecast.predicted_mean.values,
        }
    )

    OUTPUT_DIR.mkdir(exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.plot(series.index, series.values, label="Historical Revenue", marker="o")
    plt.plot(forecast_index, forecast_df["forecast_revenue"], label="Forecast Revenue", marker="o", linestyle="--")
    plt.title("Revenue Forecast")
    plt.xlabel("Date")
    plt.ylabel("Revenue")
    plt.legend()
    plt.tight_layout()
    plt.grid(True, alpha=0.3)
    plt.savefig(OUTPUT_DIR / "revenue_forecast.png")
    plt.close()

    return forecast_df


def main() -> None:
    print("Loading data...")
    df = load_data()

    print("Summarizing performance...")
    monthly, by_category = summarize_performance(df)

    print("\nTop categories by ROI:")
    print(by_category[["revenue", "expense", "profit", "roi"]].head())

    print("\nCreating visualizations in 'outputs' folder...")
    plot_trends(monthly)
    plot_roi_by_category(by_category)

    print("\nBuilding revenue forecast...")
    forecast_df = forecast_revenue(monthly, periods=6)
    print("\nRevenue forecast (next periods):")
    print(forecast_df)

    forecast_path = OUTPUT_DIR / "revenue_forecast.csv"
    forecast_df.to_csv(forecast_path, index=False)
    print(f"\nSaved forecast to: {forecast_path}")


if __name__ == "__main__":
    main()

