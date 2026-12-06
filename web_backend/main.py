"""Local-only FastAPI bridge from the Next.js interface to DataLens."""

from __future__ import annotations

import json
import math
import os
import secrets
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

import datalens as dl
from datalens.io import load_dataset


if TYPE_CHECKING:
    from datalens.training import TrainingResult


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = Path(os.environ.get("DATALENS_RUNS_DIR", PROJECT_ROOT / "runs" / "models")).resolve()
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
TITANIC_SAMPLE = PROJECT_ROOT / "examples" / "titanic_train_demo.csv"
ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xlsm"}

app = FastAPI(title="DataLens local API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.environ.get(
            "DATALENS_WEB_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
        ).split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def _safe_json(value: Any) -> Any:
    """Convert report/data values to strict JSON primitives."""
    if isinstance(value, np.generic):
        return _safe_json(value.item())
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return value.isoformat()
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(item) for item in value]
    if pd.isna(value):
        return None
    return str(value)


def _analysis_bundle(
    frame: pd.DataFrame, filename: str, *, cleaning_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    report = dl.analyse(frame)
    ranked = dl.rank_charts(frame)
    preview = json.loads(frame.head(8).to_json(orient="records", date_format="iso"))
    payload = {
        "filename": filename,
        "summary": report.summary,
        "analysis": report.to_dict(),
        "ranked_charts": [
            {
                "number": item.number,
                "chart_type": item.recommendation.chart_type,
                "title": item.recommendation.title,
                "columns": item.recommendation.columns,
                "reason": item.recommendation.reason,
                "ranking_reason": item.ranking_reason,
                "lowest_non_null_count": item.lowest_non_null_count,
            }
            for item in ranked
        ],
        "preview": preview,
    }
    if cleaning_summary is not None:
        payload["cleaning_summary"] = cleaning_summary
    return _safe_json(payload)


def _prepare_dataframe(
    frame: pd.DataFrame, options: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply explicitly selected, deterministic edits to a private copy."""
    numeric_imputers = options.get("numeric_imputers") or {}
    categorical_imputers = options.get("categorical_imputers") or {}
    excluded_columns = options.get("exclude_columns") or []
    drop_duplicates = options.get("drop_duplicates", False)
    if not isinstance(numeric_imputers, dict) or not isinstance(categorical_imputers, dict):
        raise ValueError("Imputer choices must be objects keyed by column name.")
    if not isinstance(excluded_columns, list) or any(not isinstance(name, str) for name in excluded_columns):
        raise ValueError("Excluded columns must be a list of column names.")
    if not isinstance(drop_duplicates, bool):
        raise ValueError("drop_duplicates must be true or false.")
    if any(value not in {"mean", "median", "skip"} for value in numeric_imputers.values()):
        raise ValueError("Numeric preparation choices must be mean, median, or skip.")
    if any(value not in {"constant", "most_frequent", "skip"} for value in categorical_imputers.values()):
        raise ValueError("Category preparation choices must be constant, most_frequent, or skip.")

    referenced = set(numeric_imputers) | set(categorical_imputers) | set(excluded_columns)
    unknown = referenced - set(frame.columns)
    if unknown:
        raise ValueError(f"Unknown preparation column(s): {', '.join(sorted(unknown))}")
    overlap = set(numeric_imputers) & set(categorical_imputers)
    if overlap:
        raise ValueError(f"Columns cannot have two imputer choices: {', '.join(sorted(overlap))}")

    working = frame.copy(deep=True)
    rows_before = len(working)
    duplicates_removed = 0
    if drop_duplicates:
        working = working.drop_duplicates().copy()
        duplicates_removed = rows_before - len(working)

    columns_removed = [name for name in excluded_columns if name in working.columns]
    if columns_removed:
        working = working.drop(columns=columns_removed)

    actions: list[dict[str, Any]] = []
    for name, strategy in numeric_imputers.items():
        if name in excluded_columns or strategy == "skip":
            continue
        series = working[name]
        if not pd.api.types.is_numeric_dtype(series):
            raise ValueError(f"Numeric imputation was selected for non-numeric column {name!r}.")
        missing = int(series.isna().sum())
        observed = series.dropna()
        if not missing or observed.empty:
            continue
        fill_value = observed.median() if strategy == "median" else observed.mean()
        working[name] = series.fillna(fill_value)
        actions.append({"column": name, "action": strategy, "filled_values": missing})

    for name, strategy in categorical_imputers.items():
        if name in excluded_columns or strategy == "skip":
            continue
        series = working[name]
        missing = int(series.isna().sum())
        observed = series.dropna()
        if not missing or observed.empty:
            continue
        if strategy == "constant":
            fill_value = "__missing__"
        else:
            frequencies = observed.value_counts(dropna=True, sort=True)
            fill_value = frequencies.index[0]
        working[name] = series.astype("object").where(series.notna(), fill_value)
        actions.append({"column": name, "action": strategy, "filled_values": missing})

    summary = {
        "source_rows": rows_before,
        "prepared_rows": len(working),
        "duplicate_rows_removed": duplicates_removed,
        "columns_removed": columns_removed,
        "missing_values_filled": sum(item["filled_values"] for item in actions),
        "remaining_missing_cells": int(working.isna().sum().sum()),
        "actions": actions,
    }
    return working, summary


async def _read_dataset(upload: UploadFile) -> tuple[pd.DataFrame, str]:
    filename = Path(upload.filename or "dataset.csv").name
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Choose a .csv, .xlsx, or .xlsm file.")

    content = await upload.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(400, "The selected file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Files must be 20 MB or smaller for this local demo.")

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="datalens-", suffix=suffix, delete=False) as handle:
            handle.write(content)
            temp_path = Path(handle.name)
        return load_dataset(temp_path), filename
    except (OSError, ValueError) as error:
        raise HTTPException(400, str(error)) from error
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ready", "engine": "datalens-python"}


@app.post("/api/sample")
def sample_dataset() -> dict[str, Any]:
    path = TITANIC_SAMPLE
    try:
        frame = load_dataset(path)
    except (OSError, ValueError) as error:
        raise HTTPException(500, f"Could not load the bundled Titanic demo: {error}") from error
    return _analysis_bundle(frame, path.name)


@app.get("/api/sample-file")
def sample_file() -> FileResponse:
    """Serve the checked-in public demo CSV to the local browser workspace."""
    path = TITANIC_SAMPLE
    if not path.is_file():
        raise HTTPException(404, "The bundled Titanic demo file was not found.")
    return FileResponse(path, filename=path.name, media_type="text/csv")


@app.post("/api/analyse")
async def analyse_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    frame, filename = await _read_dataset(file)
    try:
        return _analysis_bundle(frame, filename)
    except (TypeError, ValueError) as error:
        raise HTTPException(400, f"Could not analyse this dataset: {error}") from error


@app.post("/api/prepare")
async def prepare_dataset(
    file: UploadFile = File(...), options: str = Form("{}"),
) -> dict[str, Any]:
    frame, filename = await _read_dataset(file)
    try:
        config = json.loads(options)
        if not isinstance(config, dict):
            raise ValueError("Preparation options must be a JSON object.")
        prepared, summary = _prepare_dataframe(frame, config)
        return _analysis_bundle(prepared, filename, cleaning_summary=summary)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise HTTPException(400, f"Could not prepare this dataset: {error}") from error


@app.post("/api/visualise")
async def visualise_dataset(
    file: UploadFile = File(...), chart: int = Form(...),
    cleaning_options: str = Form("{}"),
) -> dict[str, Any]:
    frame, _ = await _read_dataset(file)
    try:
        config = json.loads(cleaning_options)
        if not isinstance(config, dict):
            raise ValueError("Preparation options must be a JSON object.")
        prepared, _ = _prepare_dataframe(frame, config)
        rendered = dl.visualise(prepared, chart=chart)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise HTTPException(400, str(error)) from error
    return _safe_json({
        "chart": rendered.to_dict(),
        "plot_data": rendered.plot_data.to_dict(orient="records"),
    })


def _fit_classifier(
    frame: pd.DataFrame, target: str, config: dict[str, Any],
) -> TrainingResult:
    return dl.train(
        frame,
        target=target,
        random_state=42,
        test_size=0.2,
        numeric_imputers=config.get("numeric_imputers") or {},
        categorical_imputers=config.get("categorical_imputers") or {},
        exclude_columns=config.get("exclude_columns") or [],
        include_columns=config.get("include_columns") or [],
        scaler=config.get("scaler", "standard"),
        model=config.get("model", "auto"),
        drop_duplicates=bool(config.get("drop_duplicates", False)),
    )


@app.post("/api/train")
async def train_dataset(
    file: UploadFile = File(...),
    target: str = Form(...),
    options: str = Form("{}"),
) -> dict[str, Any]:
    frame, filename = await _read_dataset(file)
    try:
        config = json.loads(options)
        if not isinstance(config, dict):
            raise ValueError("Training options must be a JSON object.")
        result = _fit_classifier(frame, target, config)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise HTTPException(400, f"Training could not start: {error}") from error

    run_id = secrets.token_hex(6)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    artifact = result.save(RUNS_DIR / f"datalens-{run_id}.joblib")
    report_path = artifact.with_suffix(".json")
    manifest = json.loads(report_path.read_text(encoding="utf-8"))
    manifest["source_filename"] = filename
    report_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return _safe_json({
        "run_id": run_id,
        "source_filename": filename,
        "artifact_name": artifact.name,
        "report_name": report_path.name,
        "result": result.to_dict(),
    })


@app.get("/api/runs/{run_id}/model")
def download_model(run_id: str) -> FileResponse:
    if len(run_id) != 12 or any(character not in "0123456789abcdef" for character in run_id):
        raise HTTPException(404, "Training run was not found.")
    path = RUNS_DIR / f"datalens-{run_id}.joblib"
    if not path.is_file():
        raise HTTPException(404, "Training run was not found.")
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")


@app.get("/api/runs/{run_id}/report")
def download_report(run_id: str) -> FileResponse:
    if len(run_id) != 12 or any(character not in "0123456789abcdef" for character in run_id):
        raise HTTPException(404, "Training run was not found.")
    path = RUNS_DIR / f"datalens-{run_id}.json"
    if not path.is_file():
        raise HTTPException(404, "Training run was not found.")
    return FileResponse(path, filename=path.name, media_type="application/json")
