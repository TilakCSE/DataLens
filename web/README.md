# DataLens Guided Workspace

This Next.js interface connects to the existing local Python package through a
small FastAPI adapter. It supports local CSV/Excel profiling, rule-based chart
recommendations, local chart rendering, classification training, diagnostics,
and downloads of the saved pipeline and JSON report.

The workspace includes optional chart preparation. Imputations and column
exclusions change only an in-memory copy used for charts; the uploaded file
remains available. The duplicate-removal choice is shared with training, and
imputer strategy choices carry into training. Training always reads the
original upload and learns imputation values inside its training folds. The
Train step explains these choices and presents recommended feature exclusions
with reasons. Identifier and high-cardinality features can be explicitly kept
when supported; category overrides are limited to 500 distinct values. Every
chart idea is shown and can be filtered by its supported type. A target field
may be suggested from a recognized column name (for example, `class` or
`label`); confirm that suggestion before training.

## Requirements

- Node.js 20.9 or newer
- Python 3.11 or newer

## Start the demo

From the repository root, install the DataLens package and local web adapter:

```powershell
python -m pip install -e ".[web]"
```

In **Terminal 1**, start the Python service from the repository root:

```powershell
python -m uvicorn web_backend.main:app --host 127.0.0.1 --port 8000
```

In **Terminal 2**, start the browser interface:

```powershell
cd web
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000), choose a local CSV or
Excel file, or use the bundled Titanic sample. To use a non-default local API
address, copy `.env.local.example` to `.env.local` before starting Next.js and
set `NEXT_PUBLIC_DATALENS_API_URL`.

The service accepts `.csv`, `.xlsx`, and `.xlsm` files up to 20 MB. Files are
temporarily written for parsing and removed; trained `.joblib` and JSON files
are stored under the Git-ignored `runs/models/` folder. This is a local demo
service without accounts or hosted deployment. Do not expose its port publicly.

## UI build

```powershell
npm run lint
npm run build
```

Design decisions and accessibility guidance are documented in
[`DESIGN_SYSTEM.md`](DESIGN_SYSTEM.md).

## Vercel deployment

[The public Titanic demo](https://datalens-theta.vercel.app) uses two Vercel
projects. Next.js rewrites same-origin API requests to the FastAPI project.
The hosted API loads the bundled dataset and returns the trained model and
report with the training response. Use the local setup above for your own files.

To reproduce the deployment, sign in to the Vercel CLI, then stage a fresh
copy of the deployable source from the repository root.

```powershell
python scripts/stage_vercel_demo.py runs/vercel/source
vercel deploy runs/vercel/source/datalens-titanic-api --prod
```

Use the FastAPI project's production URL for the frontend build. Replace
the URL below if you deploy the backend to a different project.

```powershell
vercel deploy runs/vercel/source/datalens --prod --build-env NEXT_PUBLIC_DATALENS_HOSTED_DEMO=1 --build-env DATALENS_HOSTED_API_URL=https://datalens-titanic-api.vercel.app
```
