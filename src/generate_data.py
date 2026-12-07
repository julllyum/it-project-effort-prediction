"""Generate a reproducible synthetic dataset for the project-planning case.

The generated records are educational simulations, not company data.
"""
from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_STATE = 42
N_SAMPLES = 1400
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "project_resource_planning_synthetic.csv"


def main() -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    df = pd.DataFrame(
        {
            "work_packages": rng.integers(8, 61, N_SAMPLES),
            "complexity": rng.integers(1, 6, N_SAMPLES),
            "integrations": rng.integers(1, 8, N_SAMPLES),
            "departments": rng.integers(2, 8, N_SAMPLES),
            "team_size": rng.integers(3, 16, N_SAMPLES),
            "resource_availability": rng.uniform(0.45, 1.0, N_SAMPLES).round(3),
            "test_scenarios": rng.integers(10, 121, N_SAMPLES),
            "change_requests": rng.poisson(3, N_SAMPLES),
            "data_quality": rng.integers(1, 6, N_SAMPLES),
        }
    )
    noise = rng.normal(0, 55, N_SAMPLES)
    df["labor_hours"] = (
        90
        + df["work_packages"] * 13.5
        + df["complexity"] * 58
        + df["integrations"] * 42
        + df["departments"] * 24
        + df["test_scenarios"] * 2.2
        + df["change_requests"] * 19
        + (6 - df["data_quality"]) * 28
        + (1 - df["resource_availability"]) * 260
        - df["team_size"] * 7
        + noise
    ).clip(180, None).round(1)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f"Dataset saved: {OUTPUT}")
    print(f"Rows: {len(df)}")


if __name__ == "__main__":
    main()
