# DataLens

**A local workspace for exploring data and training tabular classifiers.**

DataLens takes a CSV, Excel workbook, or pandas DataFrame from its first quality check to an evaluated, reusable classification pipeline. It brings profiling, chart exploration, preparation choices, and model evaluation into one workflow. Use the Next.js workspace in a browser, the CLI in a terminal, or the Python API in a notebook.

[Live Titanic demo](https://datalens-theta.vercel.app) · [Quick start](#quick-start) · [Workflow](#workflow) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Roadmap](#roadmap)

![DataLens profiling the bundled Titanic dataset, showing row and column counts, missing cells, and a column profile](Docs/screenshots/titanic-profile.png)

*The bundled Titanic sample has 891 rows, 12 columns, and 866 missing cells. DataLens shows which columns account for those gaps and proposes actions the user can review.*

## Workflow

| Step | What DataLens does |
| --- | --- |
| **Upload** | Opens a local CSV or Excel workbook (`.csv`, `.xlsx`, `.xlsm`). The web workspace includes the Titanic sample and accepts files up to 20 MB. |
| **Understand** | Profiles column types, distinct values, missing cells, and exact duplicate rows. Each preparation recommendation includes its reason. |
| **Prepare** | Lets the user review imputation, duplicate removal, and column exclusions on a separate chart copy. |
| **Charts** | Ranks and renders supported histograms, count bars, scatter plots, and time series. Users can switch between original and prepared data and inspect the plotted values. |
| **Train** | Asks for a target, suggests feature exclusions, and fits a classification pipeline with configurable preprocessing. Automatic mode compares logistic regression and random forest. |
| **Results** | Shows held-out metrics, per-class scores, and a confusion matrix. Exports the fitted pipeline as `.joblib` and the run report as JSON. |

![DataLens chart explorer showing the Titanic Age histogram and the calculated bin counts](Docs/screenshots/titanic-charts.png)

*Chart ideas depend on the dataset. The chart explorer displays the values and row counts behind each visualization.*

## Quick start

Clone the repository. Use Python 3.11 or newer and, for the web workspace, Node.js 20.9 or newer. The commands below are for PowerShell.

```powershell
git clone https://github.com/TilakCSE/DataLens.git
cd DataLens
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[web]"
```

On macOS or Linux, use `python3 -m venv .venv` and `.venv/bin/python` for the Python commands. For CLI and Python API use, install with `-m pip install -e .`.

### Web demo

[Open the hosted Titanic demo](https://datalens-theta.vercel.app). You can profile and prepare the sample, explore charts, train a model, and download the results. Run the local setup below to use your own dataset.

From the repository root, start the Python service in the first terminal.

```powershell
.\.venv\Scripts\python.exe -m uvicorn web_backend.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, also starting at the repository root, run the frontend.

```powershell
cd web
npm ci
npm run dev -- --hostname 127.0.0.1
```

Open [the local workspace](http://127.0.0.1:3000), load the Titanic sample, and select `Survived` as the training target. See the [web setup guide](web/README.md) for API configuration.

### CLI demo

```powershell
.\.venv\Scripts\python.exe -m datalens.cli analyse examples/titanic_train_demo.csv
.\.venv\Scripts\python.exe -m datalens.cli visualise examples/titanic_train_demo.csv --all
.\.venv\Scripts\python.exe -m datalens.cli train examples/titanic_train_demo.csv --target Survived --diagnostics --output runs/models/titanic-cli.joblib
```

Use `guide` with the same CSV for the interactive workflow. The training command saves the model and JSON report under `runs/models/`. Use a fresh output path on subsequent runs.

### Python API demo

```python
import pandas as pd
import datalens as dl

df = pd.read_csv("examples/titanic_train_demo.csv")
report = dl.analyse(df)
print(report.summary)

idea = dl.rank_charts(df)[0]
chart = dl.visualise(df, chart=idea.number)
chart.save("runs/charts/titanic.html")

result = dl.train(df, target="Survived")
print(result.test_metrics)
result.save("runs/models/titanic.joblib")
```

You can also run `.\.venv\Scripts\python.exe examples/guided_workspace_demo.py` for the complete Python walkthrough, with `--save` to export its artifacts.

## Architecture

```mermaid
flowchart LR
    Web["Next.js browser workspace"] --> API["FastAPI on localhost"]
    API --> Core["Shared DataLens Python core"]
    CLI["CLI"] --> Core
    Python["Python API"] --> Core
    Core --> Analysis["Profiles, preparation suggestions, and charts"]
    Core --> Training["scikit-learn training and evaluation"]
    Training --> Artifacts["Fitted pipeline and JSON report"]
```

| Layer | Implementation |
| --- | --- |
| Web workspace | [Next.js, React, TypeScript](web/src/app/page.tsx) |
| Local API | [FastAPI and Uvicorn](web_backend/main.py) |
| Ingestion and profiling | [pandas, openpyxl, and deterministic quality rules](src/datalens) |
| Visualization | [pandas and NumPy calculations, Plotly HTML export, and browser SVG charts](src/datalens/rendering.py) |
| Training and export | [scikit-learn pipelines and joblib](src/datalens/training.py) |

The browser talks to the local Python service. Analysis produces the same structured report through the Python API and CLI. Chart recommendations use column types and coverage. Preparing a chart copy leaves the source unchanged, and the trainer starts from the source data and fits its own imputation, encoding, and scaling within the training pipeline.

## Evaluation

The project report records an engineering validation on five public datasets. The checks covered analysis through the CLI and Python API, report parity, model training, artifact reload, and sampled prediction parity. Automatic model selection used up to three stratified cross-validation folds on the training partition and macro F1 to rank the two candidate models. A most-frequent dummy classifier provided a reference score. The selected pipeline was evaluated on a separate 20% holdout.

| Dataset | Rows | Selected classifier | Held-out macro F1 |
| --- | ---: | --- | ---: |
| Titanic (survival) | 891 | Random forest | 0.778 |
| Breast Cancer Wisconsin (Diagnostic) | 569 | Logistic regression | 0.962 |
| Mushroom | 8,124 | Random forest | 1.000 |
| Heart Disease (Cleveland, five-class target) | 303 | Random forest | 0.192 |
| Adult (5,000-row sample) | 5,000 | Logistic regression | 0.811 |

![DataLens Titanic results showing random forest, 80.4 percent accuracy, 77.8 percent macro F1, and per-class scores](Docs/screenshots/titanic-results.png)

*In the recorded Titanic web demo, random forest achieved 80.4% accuracy, 76.5% balanced accuracy, and 77.8% macro F1 on 179 held-out rows.*

These are results from one split per dataset. The five-class Cleveland result illustrates why a working pipeline still needs per-class review and why generalization claims require repeated evaluation. The current trainer is scoped to classification on independent, labelled rows. Grouped or time-ordered data needs a different splitting strategy.

[Validation results and limitations](Docs/external-validation-results.md) · [Dataset sources and reproduction instructions](Docs/validation-datasets.md) · [Titanic sample provenance](examples/TITANIC_DEMO_SOURCE.md)

## Roadmap

1. **Strengthen evaluation.** Repeat experiments across seeds and add grouped and time-aware splits. Use controlled missingness and outlier experiments to measure how preprocessing choices affect performance.
2. **Expand the no-code ML workflow.** Add regression, more estimators, and explicit tuning budgets. Evaluate tabular neural models where benchmarks justify the added complexity.
3. **Prototype grounded AI assistance.** Retrieve relevant passages from curated documentation and method references, then give an LLM those passages alongside computed DataLens facts. Evaluate embeddings, a local vector store such as Chroma, and local versus hosted models for factuality, privacy, latency, and cost. Users would still confirm targets and preparation choices.
4. **Package and distribute.** Prepare the existing Python package and CLI for a public PyPI release, improve web onboarding, and explore a VS Code extension using the same core.

## Project notes

DataLens was developed for Major Project I in the B.Tech. Computer Science and Engineering program at Navrachana University.

[Core API contract](Docs/core-contract.md) · [Chart ranking](Docs/chart-ranking.md) · [Classification diagnostics](Docs/class-diagnostics.md) · [Training design](Docs/automl-phase-contract.md)
