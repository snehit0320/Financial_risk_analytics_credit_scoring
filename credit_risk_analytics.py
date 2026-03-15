from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data_credit_sample.csv"
OUTPUT_DIR = BASE_DIR / "outputs_credit"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Credit data file not found at {path}")
    df = pd.read_csv(path)
    return df


def build_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    df = df.copy()

    # Simple engineered features
    df["debt_to_income"] = (df["existing_debt"] + df["loan_amount"]) / df["income"]
    df["monthly_installment"] = (
        df["loan_amount"] * (1 + df["interest_rate"] * df["loan_term_months"] / 12)
    ) / df["loan_term_months"]

    target = df["default"]
    features = df.drop(columns=["default", "customer_id"])
    return features, target


def train_models(
    X: pd.DataFrame, y: pd.Series
) -> Tuple[Pipeline, Pipeline, pd.DataFrame]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [
        c
        for c in X.columns
        if c not in numeric_features
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    log_reg = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    log_reg.fit(X_train, y_train)

    rf = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )
    rf.fit(X_train, y_train)

    models = {
        "logistic_regression": log_reg,
        "random_forest": rf,
    }

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Evaluation and comparison
    rows = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, y_proba)
        rows.append({"model": name, "roc_auc": auc})

        print(f"\n=== {name.upper()} ===")
        print(classification_report(y_test, y_pred, digits=3))
        print(f"ROC AUC: {auc:.3f}")

        # Confusion matrix
        disp = ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, display_labels=["No Default", "Default"]
        )
        disp.ax_.set_title(f"{name} - Confusion Matrix")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{name}_confusion_matrix.png")
        plt.close()

        # ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.2f})")
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"{name} - ROC Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{name}_roc_curve.png")
        plt.close()

    comparison = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    best_model_name = comparison.iloc[0]["model"]
    print("\nModel comparison (by ROC AUC):")
    print(comparison)
    print(f"\nBest model by ROC AUC: {best_model_name}")

    return models["logistic_regression"], models["random_forest"], comparison


def plot_risk_distribution(df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="default")
    plt.title("Default vs Non-default Count")
    plt.xlabel("Default (1 = Yes)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "default_distribution.png")
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.histplot(
        data=df,
        x="credit_score",
        hue="default",
        multiple="stack",
        bins=10,
    )
    plt.title("Credit Score Distribution by Default Status")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "credit_score_risk_distribution.png")
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x="default", y="debt_to_income")
    plt.title("Debt-to-Income vs Default")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "dti_by_default.png")
    plt.close()


def main() -> None:
    print("Loading credit data...")
    df = load_data()

    print("Building features...")
    X, y = build_features(df)

    print("\nTraining models (Logistic Regression & Random Forest)...")
    log_reg, rf, comparison = train_models(X, y)

    print("\nGenerating risk analytics visualizations in 'outputs_credit' folder...")
    # Enrich df with engineered features for plots
    df_feats, _ = build_features(df)
    df_plot = df.copy()
    df_plot["debt_to_income"] = df_feats["debt_to_income"]
    plot_risk_distribution(df_plot)

    comparison_path = OUTPUT_DIR / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    print(f"\nSaved model comparison to: {comparison_path}")
    print("\nUse the plots and metrics to support risk management and lending decisions.")


if __name__ == "__main__":
    main()

