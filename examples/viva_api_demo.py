"""Short, repeatable DataLens Python API demo for the project viva."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import datalens as dl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv", nargs="?", default="examples/titanic_train_demo.csv",
        help="CSV path (default: bundled Titanic demonstration data)",
    )
    parser.add_argument("--target", default="Survived", help="classification target")
    args = parser.parse_args()

    frame = pd.read_csv(args.csv)
    report = dl.analyse(frame)
    print("ANALYSIS SUMMARY")
    print(report.summary)
    print("First five chart ideas:")
    for idea in dl.rank_charts(frame)[:5]:
        rec = idea.recommendation
        print(f"  {idea.number}. {rec.title} [{rec.chart_type}]: {idea.ranking_reason}")

    result = dl.train(frame, target=args.target)
    details = result.to_dict()
    print("\nTRAINING SUMMARY")
    print(f"Target: {result.target}")
    print(f"Selected model: {result.model}")
    print(f"Train/test rows: {result.train_rows}/{result.test_rows}")
    print(f"CV macro F1: {result.cv_score:.3f}")
    print(f"Held-out metrics: {details['test_metrics']}")
    print(f"Excluded features for review: {result.excluded_columns}")
    print("Per-class held-out results:")
    for row in result.class_diagnostics.get("per_class", []):
        print(
            f"  {row['label']}: precision={row['precision']:.3f}, "
            f"recall={row['recall']:.3f}, F1={row['f1']:.3f}, "
            f"support={row['support']}"
        )


if __name__ == "__main__":
    main()
