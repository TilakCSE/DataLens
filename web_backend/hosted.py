"""FastAPI entrypoint for the public, Titanic-only DataLens demo."""

from __future__ import annotations

from base64 import b64encode
from io import BytesIO
import json
from typing import Annotated, Any, Literal

import joblib
from fastapi import FastAPI, Form, HTTPException

import datalens as dl
from datalens.io import load_dataset
from web_backend.main import (
    TITANIC_SAMPLE,
    _analysis_bundle,
    _fit_classifier,
    _prepare_dataframe,
    _safe_json,
)

app = FastAPI(title="DataLens Titanic demo", version="0.1.0")
Options = Annotated[str, Form(max_length=2000)]


def _parse_options(value: str) -> dict[str, Any]:
    options = json.loads(value)
    if not isinstance(options, dict):
        raise ValueError("Options must be a JSON object.")
    return options


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ready", "engine": "datalens-python", "mode": "titanic"}


@app.post("/api/sample")
def sample() -> dict[str, Any]:
    return _analysis_bundle(load_dataset(TITANIC_SAMPLE), TITANIC_SAMPLE.name)


@app.post("/api/prepare")
def prepare(options: Options = "{}") -> dict[str, Any]:
    frame = load_dataset(TITANIC_SAMPLE)
    try:
        prepared, summary = _prepare_dataframe(frame, _parse_options(options))
        return _analysis_bundle(prepared, TITANIC_SAMPLE.name, cleaning_summary=summary)
    except (TypeError, ValueError) as error:
        raise HTTPException(400, f"Could not prepare the sample: {error}") from error


@app.post("/api/visualise")
def visualise(
    chart: Annotated[int, Form(ge=1)], cleaning_options: Options = "{}",
) -> dict[str, Any]:
    frame = load_dataset(TITANIC_SAMPLE)
    try:
        prepared, _ = _prepare_dataframe(frame, _parse_options(cleaning_options))
        rendered = dl.visualise(prepared, chart=chart)
    except (TypeError, ValueError) as error:
        raise HTTPException(400, f"Could not render the chart: {error}") from error

    return _safe_json({
        "chart": rendered.to_dict(),
        "plot_data": rendered.plot_data.to_dict(orient="records"),
    })


@app.post("/api/train")
def train(
    target: Annotated[Literal["Survived"], Form()], options: Options = "{}",
) -> dict[str, Any]:
    frame = load_dataset(TITANIC_SAMPLE)
    try:
        result = _fit_classifier(frame, target, _parse_options(options))
    except (TypeError, ValueError) as error:
        raise HTTPException(400, f"Training could not start: {error}") from error

    artifact_name = "datalens-titanic.joblib"
    artifact = BytesIO()
    joblib.dump(result.pipeline, artifact, compress=3)
    manifest = result.manifest(artifact_name)
    manifest["source_filename"] = TITANIC_SAMPLE.name
    return _safe_json({
        "artifact_name": artifact_name,
        "report_name": "datalens-titanic.json",
        "result": result.to_dict(),
        "model_base64": b64encode(artifact.getvalue()).decode("ascii"),
        "report": manifest,
    })
