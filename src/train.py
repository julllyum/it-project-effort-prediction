"""Train and compare two MLP regressors with a median baseline."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "project_resource_planning_synthetic.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
TARGET = "labor_hours"


def make_model(hidden_layers: tuple[int, ...]) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                MLPRegressor(
                    hidden_layer_sizes=hidden_layers,
                    activation="relu",
                    solver="adam",
                    learning_rate_init=0.001,
                    max_iter=700,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=25,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Run `python src/generate_data.py` first."
        )

    df = pd.read_csv(DATA_PATH)
    X, y = df.drop(columns=TARGET), df[TARGET]

    # Keep the test split untouched during architecture selection.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.1875, random_state=RANDOM_STATE
    )

    candidates = {
        "ANN_A_32_16": make_model((32, 16)),
        "ANN_B_64_32_16": make_model((64, 32, 16)),
    }
    validation_mae: dict[str, float] = {}
    for name, candidate in candidates.items():
        candidate.fit(X_train, y_train)
        validation_mae[name] = float(
            mean_absolute_error(y_val, candidate.predict(X_val))
        )

    selected_name = min(validation_mae, key=validation_mae.get)
    selected_model = candidates[selected_name]
    selected_model.fit(X_train_val, y_train_val)

    baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
    results = {
        "Baseline_median": calculate_metrics(y_test, baseline.predict(X_test)),
        selected_name: calculate_metrics(y_test, selected_model.predict(X_test)),
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Generate predictions for the test dataset
    test_predictions = selected_model.predict(X_test)

    # Create a plot: actual vs predicted values
    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        test_predictions,
        alpha=0.6,
        label="Test projects"
    )

    # Ideal prediction line
    min_value = min(y_test.min(), test_predictions.min())
    max_value = max(y_test.max(), test_predictions.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        label="Ideal prediction"
    )

    plt.xlabel("Actual labor hours")
    plt.ylabel("Predicted labor hours")
    plt.title("Actual vs Predicted Project Labor Hours")

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Save the plot
    plt.savefig(
        ARTIFACTS_DIR / "prediction_vs_actual.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Prediction plot saved: artifacts/prediction_vs_actual.png")

    joblib.dump(selected_model, ARTIFACTS_DIR / "best_model.joblib")
    joblib.dump(list(X.columns), ARTIFACTS_DIR / "feature_order.joblib")
    pd.DataFrame(results).T.to_csv(
        ARTIFACTS_DIR / "test_metrics.csv", encoding="utf-8-sig"
    )
    with (ARTIFACTS_DIR / "validation_selection.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            {"validation_MAE": validation_mae, "selected_model": selected_name},
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("Validation MAE:")
    print(pd.Series(validation_mae).round(3))
    print("\nTest metrics:")
    print(pd.DataFrame(results).T.round(3))
    print(f"\nSelected model: {selected_name}")


if __name__ == "__main__":
    main()
