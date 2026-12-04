"""Demonstrate shared training choices and explicit feature retention."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import datalens as dl


def main() -> None:
    rows = 60
    frame = pd.DataFrame(
        {
            "record_id": range(rows),
            "customer_ref": [f"ref-{index}" for index in range(rows)],
            "age": [
                None if index % 13 == 0 else float(18 + index % 40)
                for index in range(rows)
            ],
            "group": [
                None if index % 11 == 0 else ("A" if index % 2 else "B")
                for index in range(rows)
            ],
            "outcome": [index % 2 for index in range(rows)],
        }
    )
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    result = dl.train(
        frame,
        target="outcome",
        model="random_forest",
        numeric_imputers={"age": "mean"},
        drop_duplicates=True,
        include_columns=["record_id", "customer_ref"],
    )
    artifact = result.save(Path("runs/models/training-choices-demo.joblib"))

    print(f"Rows removed before the split: {result.dropped_duplicate_rows}")
    print(f"Explicitly retained features: record_id, customer_ref")
    print(f"Age imputation strategy: {result.preprocessing['numeric_imputers']['age']}")
    print(f"Selected model: {result.model}; held-out macro F1: {result.test_metrics['f1_macro']:.3f}")
    print(f"Saved pipeline: {artifact}")
    for warning in result.warnings:
        if "User chose to keep" in warning:
            print(f"Review note: {warning}")


if __name__ == "__main__":
    main()
