"""Run the public DataLens analysis, chart, and classification APIs together."""

from __future__ import annotations

import argparse
import secrets
from pathlib import Path

import pandas as pd

import datalens as dl


def main() -> None:
    parser = argparse.ArgumentParser(description="Try the DataLens guided workspace core")
    parser.add_argument(
        "csv", nargs="?", type=Path,
        default=Path(__file__).with_name("titanic_train_demo.csv"),
        help="CSV dataset (default: the bundled Titanic training sample)",
    )
    parser.add_argument("--target", default="Survived", help="Classification target (default: Survived)")
    parser.add_argument("--save", action="store_true", help="Save a local model and chart under runs/")
    args = parser.parse_args()

    frame = pd.read_csv(args.csv)
    report = dl.analyse(frame)
    print("DataLens | guided workspace Python API demo")
    print(f"Dataset: {args.csv.name} · {report.row_count:,} rows · {report.column_count} columns")
    print(f"Quality findings: {len(report.quality_issues)} · reviewable suggestions: {len(report.cleaning_suggestions)}")
    for issue in report.quality_issues[:4]:
        print(f"  {issue.severity.upper()}: {issue.message}")

    ranked = dl.rank_charts(frame)
    print(f"\nChart ideas: {len(ranked)}")
    if ranked:
        selected = ranked[0]
        chart = dl.visualise(frame, chart=selected.number)
        facts = chart.to_dict()
        print(f"Rendered: {facts['title']} ({facts['chart_type']})")
        print(f"Plotted rows: {facts['plotted_rows']:,}/{facts['source_rows']:,}")
        print(f"Transformation: {facts['transformation']}")
        print(chart.plot_data.head(5).to_string(index=False))
    else:
        chart = None
        print("No chart suggestion is available for this dataset.")

    result = dl.train(frame, target=args.target, random_state=42, test_size=0.2)
    metrics = result.to_dict()["test_metrics"]
    print(f"\nTraining: {result.model} · target {result.target}")
    print(f"Selected using training-only CV macro F1: {result.cv_score:.3f}")
    print("Held-out metrics: " + ", ".join(f"{key}={value:.3f}" for key, value in metrics.items()))
    print(f"Class diagnostics: {len(result.class_diagnostics['per_class'])} target classes")

    if args.save:
        token = secrets.token_hex(4)
        model_path = Path("runs/models") / f"guided-demo-{token}.joblib"
        result.save(model_path)
        print(f"Saved model and report: {model_path}")
        if chart is not None:
            chart_path = Path("runs/charts") / f"guided-demo-{token}.html"
            chart.save(chart_path)
            print(f"Saved interactive chart: {chart_path}")


if __name__ == "__main__":
    main()
