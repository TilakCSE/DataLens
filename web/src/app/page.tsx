"use client";

import { ChangeEvent, DragEvent, FormEvent, useEffect, useMemo, useState } from "react";

const HOSTED_DEMO = process.env.NEXT_PUBLIC_DATALENS_HOSTED_DEMO === "1";
const API_URL = HOSTED_DEMO ? "" : (process.env.NEXT_PUBLIC_DATALENS_API_URL ?? "http://127.0.0.1:8000");
const STEPS = [HOSTED_DEMO ? "Sample" : "Upload", "Understand", "Prepare", "Charts", "Train", "Results"] as const;

type ColumnProfile = {
  name: string;
  kind: string;
  source_dtype: string;
  non_null_count: number;
  missing_count: number;
  unique_count: number;
  statistics?: Record<string, unknown>;
};
type AnalysisBundle = {
  filename: string;
  summary: { rows: number; columns: number; duplicate_rows: number; quality_issues: number; recommendations: number; cleaning_suggestions: number };
  analysis: {
    row_count: number;
    column_count: number;
    duplicate_row_count: number;
    columns: ColumnProfile[];
    quality_issues: Array<{ code: string; message: string; severity: string; columns: string[] }>;
    cleaning_suggestions: Array<{ column: string | null; issue: string; recommended_action: string; alternatives: string[]; reason: string }>;
  };
  ranked_charts: Array<{ number: number; chart_type: string; title: string; columns: string[]; reason: string; ranking_reason: string; lowest_non_null_count: number }>;
  preview: Array<Record<string, unknown>>;
  cleaning_summary?: CleaningSummary;
};
type PreparationOptions = { numeric_imputers: Record<string, string>; categorical_imputers: Record<string, string>; exclude_columns: string[]; drop_duplicates: boolean };
type TrainingImputerOverrides = { numeric: Record<string, "median" | "mean">; categorical: Record<string, "constant" | "most_frequent"> };
type CleaningSummary = { source_rows: number; prepared_rows: number; duplicate_rows_removed: number; columns_removed: string[]; missing_values_filled: number; remaining_missing_cells: number; actions: Array<{ column: string; action: string; filled_values: number }> };
type TargetHint = { name: string; reason: string };
type RenderedChart = { chart_type: string; title: string; columns: string[]; reason: string; source_rows: number; plotted_rows: number; excluded_rows: number; plotted_points: number; transformation: string };
type ChartBundle = { chart: RenderedChart; plot_data: Array<Record<string, unknown>> };
type TrainingDownloads =
  | { run_id: string; artifact_name: string; report_name: string }
  | { model_base64: string; report: Record<string, unknown>; artifact_name: string; report_name: string };
type TrainingBundle = TrainingDownloads & { result: {
  target: string; model: string; train_rows: number; test_rows: number; cv_score: number;
  test_metrics: Record<string, number>; feature_columns: string[]; excluded_columns: string[];
  warnings: string[]; preprocessing: { numeric_imputers: Record<string, string>; categorical_imputers: Record<string, string>; scaler_for_logistic_regression: string };
  class_diagnostics: { labels: Array<string | number>; train_support: number[]; per_class: Array<{ label: string | number; precision: number; recall: number; f1: number; support: number }>; confusion_matrix: number[][]; matrix_rows: string; matrix_columns: string };
} };

const fmt = (value: number) => new Intl.NumberFormat("en-US").format(value);
const pct = (value: number, total: number) => total ? `${Math.round((value / total) * 100)}%` : "0%";
const displayValue = (value: unknown) => value === null || value === undefined ? "—" : String(value);

function recommendTarget(columns: ColumnProfile[]): TargetHint | null {
  const candidates = columns.filter((column) =>
    column.non_null_count > 0 && ["categorical", "boolean", "numeric"].includes(column.kind)
      && column.unique_count >= 2 && column.unique_count <= 20,
  );
  const names = ["target", "label", "class", "outcome", "diagnosis", "survived", "species", "churn", "default", "y"];
  for (const name of names) {
    const found = candidates.find((column) => column.name.trim().toLowerCase().replace(/[^a-z0-9]/g, "") === name);
    if (found) return { name: found.name, reason: `“${found.name}” has ${found.unique_count} observed classes and its name matches a common label field.` };
  }
  return null;
}

function recommendedPreparation(bundle: AnalysisBundle): PreparationOptions {
  const result: PreparationOptions = { numeric_imputers: {}, categorical_imputers: {}, exclude_columns: [], drop_duplicates: false };
  for (const suggestion of bundle.analysis.cleaning_suggestions) {
    if (suggestion.issue === "duplicate_rows") result.drop_duplicates = true;
    if (["identifier", "high_cardinality"].includes(suggestion.issue) && suggestion.column) result.exclude_columns.push(suggestion.column);
    if (suggestion.issue !== "missing_values" || !suggestion.column) continue;
    const column = bundle.analysis.columns.find((item) => item.name === suggestion.column);
    if (suggestion.recommended_action === "exclude_column") result.exclude_columns.push(suggestion.column);
    else if (column?.kind === "numeric") result.numeric_imputers[suggestion.column] = suggestion.recommended_action;
    else result.categorical_imputers[suggestion.column] = suggestion.recommended_action;
  }
  result.exclude_columns = [...new Set(result.exclude_columns)];
  return result;
}

function recommendedTrainingExclusions(bundle: AnalysisBundle): string[] {
  return bundle.analysis.cleaning_suggestions
    .filter((suggestion) => suggestion.recommended_action === "exclude_column" && suggestion.column)
    .map((suggestion) => suggestion.column as string);
}

async function readError(response: Response): Promise<string> {
  try {
    const body = await response.json();
    return typeof body.detail === "string" ? body.detail : "The request could not be completed. Try again.";
  } catch {
    return HOSTED_DEMO
      ? "The hosted DataLens service could not be reached. Try again shortly."
      : "The local DataLens service could not be reached. Start the Python API and try again.";
  }
}

function Brand() {
  return <div className="brand"><span className="brand-mark" aria-hidden="true">D</span><span>DataLens</span><span className="local-badge"><span className="online-dot" />{HOSTED_DEMO ? "DEMO" : "LOCAL"}</span></div>;
}

function StepRail({ current, onSelect, ready, hasResults }: { current: number; onSelect: (step: number) => void; ready: boolean; hasResults: boolean }) {
  return <nav className="step-rail" aria-label="Data analysis workflow">
    <p className="rail-label">WORKFLOW</p>
    {STEPS.map((label, index) => {
      const locked = (index > 0 && !ready) || (index === 5 && !hasResults);
      return <button key={label} className={`step-link ${current === index ? "active" : ""} ${index < current ? "complete" : ""}`} disabled={locked} onClick={() => onSelect(index)} aria-current={current === index ? "step" : undefined}>
        <span className="step-number" aria-hidden="true">{index < current ? "✓" : index + 1}</span><span>{label}</span>
      </button>;
    })}
    <div className="rail-note"><p className="rail-label">WORKSPACE</p><strong>{HOSTED_DEMO ? "Public sample" : "Private by default"}</strong><p>{HOSTED_DEMO ? "This workspace runs on the bundled Titanic dataset." : "Your file is processed by the local Python service on this machine."}</p><span className="privacy-tag"><span className="online-dot" />{HOSTED_DEMO ? "TITANIC" : "LOCAL FILE"}</span></div>
  </nav>;
}

function MetricCard({ label, value, note, tone = "blue" }: { label: string; value: string; note: string; tone?: string }) {
  return <article className="metric-card"><div className="metric-top"><span className={`metric-icon ${tone}`} aria-hidden="true">{label.slice(0, 1)}</span><span className="metric-label">{label}</span></div><strong className="metric-value">{value}</strong><span className="metric-note">{note}</span></article>;
}

function ChartPreview({ bundle }: { bundle: ChartBundle }) {
  const { chart, plot_data: data } = bundle;
  const width = 720, height = 300, left = 54, right = 20, top = 18, bottom = 42;
  const innerW = width - left - right, innerH = height - top - bottom;
  const type = chart.chart_type;
  const xKey = type === "histogram" ? "bin_start" : type === "bar" ? "category" : type === "line" ? "date" : chart.columns[0];
  const yKey = type === "histogram" || type === "bar" ? "count" : chart.columns[1];
  const yValues = data.map((item) => Number(item[yKey])).filter(Number.isFinite);
  const maximum = Math.max(1, ...yValues);
  const minimum = Math.min(0, ...yValues);
  const xNumber = (item: Record<string, unknown>, index: number) => {
    if (type === "bar") return index;
    const n = type === "histogram" ? (Number(item.bin_start) + Number(item.bin_end)) / 2 : type === "line" ? new Date(String(item.date)).getTime() : Number(item[xKey]);
    return Number.isFinite(n) ? n : index;
  };
  const xs = data.map(xNumber);
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  const x = (value: number, index: number) => type === "bar" ? left + (data.length <= 1 ? innerW / 2 : (index + .5) * innerW / data.length) : left + (xMax === xMin ? innerW / 2 : ((value - xMin) / (xMax - xMin)) * innerW);
  const y = (value: number) => top + innerH - ((value - minimum) / Math.max(1, maximum - minimum)) * innerH;
  const safePoints = data.length > 240 ? data.filter((_, index) => index % Math.ceil(data.length / 240) === 0) : data;
  const linePath = safePoints.map((item, index) => {
    const originalIndex = data.indexOf(item);
    return `${index === 0 ? "M" : "L"}${x(xs[originalIndex], originalIndex).toFixed(1)},${y(Number(item[yKey])).toFixed(1)}`;
  }).join(" ");
  const barWidth = Math.max(2, Math.min(44, innerW / Math.max(1, data.length) * (type === "histogram" ? .9 : .68)));
  return <div className="chart-wrap">
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-labelledby="chart-title chart-desc" className="chart-svg">
      <title id="chart-title">{chart.title}</title><desc id="chart-desc">{chart.chart_type} generated from {fmt(chart.plotted_rows)} plotted rows. The values are listed below the chart.</desc>
      {[0, 1, 2, 3].map((tick) => { const value = maximum * (1 - tick / 3); const yy = y(value); return <g key={tick}><line x1={left} x2={width - right} y1={yy} y2={yy} className="chart-grid"/><text x={left - 9} y={yy + 4} textAnchor="end" className="chart-tick">{Math.round(value)}</text></g>; })}
      <line x1={left} x2={width - right} y1={height - bottom} y2={height - bottom} className="chart-axis" />
      {(type === "histogram" || type === "bar") && data.map((item, index) => {
        const xx = x(xs[index], index), yy = y(Number(item[yKey]));
        return <g key={index}><rect x={xx - barWidth / 2} y={yy} width={barWidth} height={Math.max(0, height - bottom - yy)} rx="3" className="chart-bar"><title>{type === "bar" ? `${String(item.category)}: ${String(item.count)} rows` : `${String(item.bin_start)}–${String(item.bin_end)}: ${String(item.count)} rows`}</title></rect></g>;
      })}
      {(type === "line" || type === "scatter") && <path d={linePath} className={type === "line" ? "chart-line" : "chart-scatter-path"} />}
      {(type === "line" || type === "scatter") && safePoints.map((item) => {
        const sourceIndex = data.indexOf(item); return <circle key={sourceIndex} cx={x(xs[sourceIndex], sourceIndex)} cy={y(Number(item[yKey]))} r={type === "scatter" ? 4 : 3} className="chart-point"><title>{`${displayValue(item[xKey])}, ${displayValue(item[yKey])}`}</title></circle>;
      })}
      <text x={left} y={height - 10} className="chart-axis-label">{chart.columns[0]}</text><text x={width - right} y={height - 10} textAnchor="end" className="chart-axis-label">{type === "histogram" || type === "bar" ? "Count" : chart.columns[1]}</text>
    </svg>
    {data.length > 0 && <div className="chart-table-wrap"><table className="chart-data-table"><caption>Plotted values (first {Math.min(10, data.length)} rows of {fmt(data.length)})</caption><thead><tr>{Object.keys(data[0]).map((key) => <th key={key} scope="col">{key.replaceAll("_", " ")}</th>)}</tr></thead><tbody>{data.slice(0, 10).map((row, index) => <tr key={index}>{Object.keys(data[0]).map((key) => <td key={key}>{displayValue(row[key])}</td>)}</tr>)}</tbody></table></div>}
  </div>;
}

function downloadFile(data: Blob, name: string) {
  const url = URL.createObjectURL(data);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1500);
}

function RunDownloads({ training }: { training: TrainingBundle }) {
  if ("run_id" in training) {
    const runUrl = API_URL + "/api/runs/" + training.run_id;
    return <div className="download-actions">
      <a className="button button-secondary" href={runUrl + "/report"} download>Download report</a>
      <a className="button button-primary" href={runUrl + "/model"} download>Download model</a>
    </div>;
  }

  function downloadModel() {
    if ("model_base64" in training) {
      const binary = window.atob(training.model_base64);
      const bytes = Uint8Array.from(binary, (value) => value.charCodeAt(0));
      downloadFile(new Blob([bytes], { type: "application/octet-stream" }), training.artifact_name);
    }
  }

  return <div className="download-actions">
    <button className="button button-secondary" type="button" onClick={() => {
      downloadFile(new Blob([JSON.stringify(training.report, null, 2)], { type: "application/json" }), training.report_name);
    }}>Download report</button>
    <button className="button button-primary" type="button" onClick={downloadModel}>Download model</button>
  </div>;
}

function ConfusionMatrix({ diagnostics }: { diagnostics: TrainingBundle["result"]["class_diagnostics"] }) {
  if (!diagnostics?.confusion_matrix?.length) return <p className="muted-copy">No class-level diagnostics were returned.</p>;
  const max = Math.max(1, ...diagnostics.confusion_matrix.flat());
  return <div className="matrix-wrap"><table className="matrix-table"><caption>Rows are actual labels; columns are predicted labels.</caption><thead><tr><th scope="col">Actual ↓ / Predicted →</th>{diagnostics.labels.map((label) => <th key={String(label)} scope="col">{String(label)}</th>)}</tr></thead><tbody>{diagnostics.confusion_matrix.map((row, ri) => <tr key={ri}><th scope="row">{String(diagnostics.labels[ri])}</th>{row.map((value, ci) => <td key={ci} style={{ backgroundColor: `rgba(30, 64, 175, ${.06 + (value / max) * .38})` }}>{value}</td>)}</tr>)}</tbody></table></div>;
}

export default function Home() {
  const [step, setStep] = useState(0);
  const [file, setFile] = useState<File | null>(null);
  const [bundle, setBundle] = useState<AnalysisBundle | null>(null);
  const [preparedBundle, setPreparedBundle] = useState<AnalysisBundle | null>(null);
  const [preparation, setPreparation] = useState<PreparationOptions>({ numeric_imputers: {}, categorical_imputers: {}, exclude_columns: [], drop_duplicates: false });
  const [chartDataView, setChartDataView] = useState<"original" | "prepared">("original");
  const [chartSource, setChartSource] = useState<"original" | "prepared">("original");
  const [chartTypeFilter, setChartTypeFilter] = useState("all");
  const [chart, setChart] = useState<ChartBundle | null>(null);
  const [training, setTraining] = useState<TrainingBundle | null>(null);
  const [target, setTarget] = useState("");
  const [model, setModel] = useState("auto");
  const [scaler, setScaler] = useState("standard");
  const [excluded, setExcluded] = useState<string[]>([]);
  const [included, setIncluded] = useState<string[]>([]);
  const [trainingImputerOverrides, setTrainingImputerOverrides] = useState<TrainingImputerOverrides>({ numeric: {}, categorical: {} });
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [apiReady, setApiReady] = useState(false);
  const [dragging, setDragging] = useState(false);

  useEffect(() => { fetch(`${API_URL}/api/health`).then((res) => setApiReady(res.ok)).catch(() => setApiReady(false)); }, []);

  const targetHint = useMemo(() => recommendTarget(bundle?.analysis.columns ?? []), [bundle]);

  const activeSuggestion = useMemo(() => {
    if (step === 0 && HOSTED_DEMO) return "Load the Titanic sample to see what DataLens can measure and explain.";
    if (!bundle) return "Load a dataset to see measured quality findings and the next useful step.";
    if (step === 0) return "Choose a local CSV or Excel file. DataLens reads it on this machine.";
    if (step === 1) return bundle.analysis.quality_issues[0]?.message ?? "No quality issues were reported by the current checks.";
    if (step === 2) return preparedBundle?.cleaning_summary ? `${preparedBundle.cleaning_summary.missing_values_filled} missing values filled; ${preparedBundle.cleaning_summary.duplicate_rows_removed} duplicates removed from the chart copy.` : "Choose actions for a chart copy. Duplicate handling and imputer strategy choices also carry into training.";
    if (step === 3) return chart ? chart.chart.reason : `Review ranked chart ideas for the ${chartDataView === "prepared" ? "prepared copy" : "original data"}.`;
    if (step === 4) return targetHint ? `Suggested target: ${targetHint.name}. ${targetHint.reason}` : "Choose the labelled outcome column you want the model to predict.";
    return training ? `${training.result.model.replaceAll("_", " ")} was selected using training-only cross-validation.` : "Held-out results appear after training completes.";
  }, [bundle, chart, chartDataView, preparedBundle, step, targetHint, training]);

  function showAnalysis(data: AnalysisBundle) {
    setBundle(data); setPreparedBundle(null); setChart(null); setTraining(null);
    setTarget(recommendTarget(data.analysis.columns)?.name ?? "");
    setPreparation(recommendedPreparation(data)); setChartDataView("original"); setChartTypeFilter("all");
    setExcluded(recommendedTrainingExclusions(data)); setIncluded([]);
    setTrainingImputerOverrides({ numeric: {}, categorical: {} }); setStep(1);
  }

  function datasetForm() {
    if (!bundle || (!HOSTED_DEMO && !file)) return null;
    const form = new FormData();
    if (file && !HOSTED_DEMO) form.append("file", file);
    return form;
  }

  async function analyseFile(selected: File) {
    setError(""); setBusy("analyse"); setFile(selected); setBundle(null); setPreparedBundle(null); setChart(null); setTraining(null); setStep(0);
    try {
      const form = new FormData(); form.append("file", selected);
      const response = await fetch(`${API_URL}/api/analyse`, { method: "POST", body: form });
      if (!response.ok) throw new Error(await readError(response));
      showAnalysis(await response.json());
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Unable to analyse this file."); }
    finally { setBusy(""); }
  }

  async function loadSample() {
    setError(""); setBusy("sample");
    try {
      if (HOSTED_DEMO) {
        const response = await fetch("/api/sample", { method: "POST" });
        if (!response.ok) throw new Error(await readError(response));
        showAnalysis(await response.json());
        return;
      }
      const response = await fetch(`${API_URL}/api/sample-file`);
      if (!response.ok) throw new Error(await readError(response));
      const blob = await response.blob();
      await analyseFile(new File([blob], "titanic_train_demo.csv", { type: "text/csv" }));
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Unable to load the Titanic sample."); }
    finally { setBusy(""); }
  }

  function handleInput(event: ChangeEvent<HTMLInputElement>) { const selected = event.target.files?.[0]; if (selected) void analyseFile(selected); event.target.value = ""; }
  function handleDrop(event: DragEvent<HTMLDivElement>) { event.preventDefault(); setDragging(false); const selected = event.dataTransfer.files?.[0]; if (selected) void analyseFile(selected); }

  async function applyPreparation() {
    const form = datasetForm();
    if (!form) return;
    setBusy("prepare"); setError(""); setChart(null);
    try {
      form.append("options", JSON.stringify(preparation));
      const response = await fetch(`${API_URL}/api/prepare`, { method: "POST", body: form });
      if (!response.ok) throw new Error(await readError(response));
      const data: AnalysisBundle = await response.json();
      setPreparedBundle(data); setChartDataView("prepared");
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Could not prepare a working copy."); }
    finally { setBusy(""); }
  }

  async function renderChart(number: number) {
    const form = datasetForm();
    if (!form) return;
    setBusy(`chart-${number}`); setError("");
    try {
      form.append("chart", String(number));
      if (chartDataView === "prepared") form.append("cleaning_options", JSON.stringify(preparation));
      const response = await fetch(`${API_URL}/api/visualise`, { method: "POST", body: form });
      if (!response.ok) throw new Error(await readError(response));
      setChart(await response.json()); setChartSource(chartDataView);
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Could not render this chart."); }
    finally { setBusy(""); }
  }

  async function submitTraining(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = datasetForm();
    if (!form || !bundle || !target) return;
    setBusy("train"); setError("");
    const numericImputers: Record<string, string> = {};
    const categoricalImputers: Record<string, string> = {};
    for (const column of bundle.analysis.columns) {
      if (column.name === target || !column.missing_count) continue;
      if (column.kind === "numeric") {
        const inherited = preparation.numeric_imputers[column.name];
        numericImputers[column.name] = trainingImputerOverrides.numeric[column.name]
          ?? (inherited === "mean" || inherited === "median" ? inherited : "median");
      } else if (["categorical", "boolean"].includes(column.kind)) {
        const inherited = preparation.categorical_imputers[column.name];
        categoricalImputers[column.name] = trainingImputerOverrides.categorical[column.name]
          ?? (inherited === "most_frequent" || inherited === "constant" ? inherited : "constant");
      }
    }
    const options = {
      model, scaler, numeric_imputers: numericImputers, categorical_imputers: categoricalImputers,
      exclude_columns: excluded.filter((name) => name !== target),
      include_columns: included.filter((name) => name !== target),
      drop_duplicates: preparation.drop_duplicates,
    };
    try {
      form.append("target", target); form.append("options", JSON.stringify(options));
      const response = await fetch(`${API_URL}/api/train`, { method: "POST", body: form });
      if (!response.ok) throw new Error(await readError(response));
      setTraining(await response.json()); setStep(5);
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Training could not start."); }
    finally { setBusy(""); }
  }

  function toggleExcluded(name: string) { setExcluded((previous) => previous.includes(name) ? previous.filter((item) => item !== name) : [...previous, name]); }
  function decideRecommendedFeature(name: string, exclude: boolean) {
    setExcluded((previous) => exclude ? [...new Set([...previous, name])] : previous.filter((item) => item !== name));
    setIncluded((previous) => exclude ? previous.filter((item) => item !== name) : [...new Set([...previous, name])]);
  }
  function moveTo(next: number) { if (next > 0 && !bundle) return; if (next === 5 && !training) return; setError(""); setStep(next); }

  const columns = bundle?.analysis.columns ?? [];
  const missingSuggestions = bundle?.analysis.cleaning_suggestions.filter((suggestion) => suggestion.issue === "missing_values" && suggestion.column) ?? [];
  const exclusionSuggestions = bundle?.analysis.cleaning_suggestions.filter((suggestion) => ["identifier", "high_cardinality"].includes(suggestion.issue) && suggestion.column) ?? [];
  const trainingExclusionSuggestions = bundle?.analysis.cleaning_suggestions.filter((suggestion) => suggestion.recommended_action === "exclude_column" && suggestion.column && suggestion.column !== target) ?? [];
  const targetCandidates = columns.filter((column) =>
    (!HOSTED_DEMO || column.name === "Survived") && column.non_null_count > 0 && ["categorical", "boolean", "numeric"].includes(column.kind)
      && column.unique_count >= 2 && column.unique_count <= 20,
  );
  const featureCandidates = columns.filter((column) => column.name !== target && column.non_null_count > 0 && ["numeric", "categorical", "boolean"].includes(column.kind));
  const suggestedTrainingNames = new Set(trainingExclusionSuggestions.map((suggestion) => suggestion.column as string));
  const otherFeatureCandidates = featureCandidates.filter((column) => !suggestedTrainingNames.has(column.name));
  const missingTrainingColumns = columns.filter((column) => column.name !== target && column.missing_count > 0 && ["numeric", "categorical", "boolean"].includes(column.kind));
  function trainingImputerChoice(column: ColumnProfile): string {
    if (column.kind === "numeric") {
      const inherited = preparation.numeric_imputers[column.name];
      return trainingImputerOverrides.numeric[column.name] ?? (inherited === "mean" || inherited === "median" ? inherited : "median");
    }
    const inherited = preparation.categorical_imputers[column.name];
    return trainingImputerOverrides.categorical[column.name] ?? (inherited === "most_frequent" || inherited === "constant" ? inherited : "constant");
  }
  function trainingImputerSource(column: ColumnProfile): string {
    const hasOverride = column.kind === "numeric"
      ? trainingImputerOverrides.numeric[column.name] !== undefined
      : trainingImputerOverrides.categorical[column.name] !== undefined;
    if (hasOverride) return "training override";
    const inherited = column.kind === "numeric"
      ? preparation.numeric_imputers[column.name]
      : preparation.categorical_imputers[column.name];
    return inherited && inherited !== "skip" ? "Prepare choice" : "recommended default";
  }
  function canIncludeFeatureOverride(column: ColumnProfile | undefined): boolean {
    if (!column || !column.non_null_count || ["datetime", "unknown"].includes(column.kind)) return false;
    return !(column.kind === "categorical" && column.unique_count > 500);
  }
  const chartBundle = chartDataView === "prepared" && preparedBundle ? preparedBundle : bundle;
  const chartTypeCounts = (chartBundle?.ranked_charts ?? []).reduce<Record<string, number>>((counts, idea) => {
    counts[idea.chart_type] = (counts[idea.chart_type] ?? 0) + 1;
    return counts;
  }, {});
  const visibleChartIdeas = (chartBundle?.ranked_charts ?? []).filter((idea) => chartTypeFilter === "all" || idea.chart_type === chartTypeFilter);

  return <main className="app-shell">
    <header className="topbar"><div className="topbar-left"><Brand /><span className="header-divider" /><span className="file-title">{bundle?.filename ?? file?.name ?? "No dataset selected"}</span>{(bundle || file) && <span className="file-pill">{HOSTED_DEMO ? "PUBLIC SAMPLE" : "LOCAL FILE"}</span>}</div><div className="topbar-right"><span className="run-label">Current run</span><span className="run-state">{training ? "Complete" : bundle ? "Draft" : "New workspace"}</span><span className={`api-state ${apiReady ? "ready" : "offline"}`}><span className="online-dot" />{apiReady ? "Python engine ready" : "Python engine offline"}</span></div></header>
    <div className="mobile-progress" aria-label={`Step ${step + 1} of ${STEPS.length}: ${STEPS[step]}`}><span>STEP {step + 1} OF {STEPS.length}</span><strong>{STEPS[step]}</strong><div className="progress-track"><span style={{ width: `${((step + 1) / STEPS.length) * 100}%` }} /></div><div className="mobile-steps">{STEPS.map((label, index) => <button key={label} aria-label={`Go to ${label}`} aria-current={step === index ? "step" : undefined} disabled={index > 0 && !bundle || index === 5 && !training} onClick={() => moveTo(index)} className={step === index ? "selected" : index < step ? "done" : ""} />)}</div></div>
    <div className="workspace-layout">
      <StepRail current={step} onSelect={moveTo} ready={Boolean(bundle)} hasResults={Boolean(training)} />
      <section className="work-area" aria-live="polite">
        <div className="step-content" key={step}>
        <div className="step-kicker"><span className="step-kicker-dot" />STEP {step + 1} OF {STEPS.length} <span>/</span> {STEPS[step].toUpperCase()}</div>
        {step === 0 && (HOSTED_DEMO ? <>
          <div className="heading-row"><div><h1>Explore the Titanic dataset</h1><p className="lead">Find data quality issues, explore charts, and train a model to predict survival.</p></div></div>
          <div className="drop-zone">
            <h2>Try the full DataLens workflow</h2>
            <p>891 passengers, 12 columns, and real missing values.</p>
            <button className="button button-primary" type="button" onClick={() => void loadSample()} disabled={Boolean(busy)}>
              {busy ? "Loading sample…" : "Load Titanic sample"}
            </button>
          </div>
          <p className="field-hint">To use your own CSV or Excel file, <a href="https://github.com/TilakCSE/DataLens#quick-start">run DataLens locally</a>.</p>
        </> : <>
          <div className="heading-row"><div><h1>Start with your data</h1><p className="lead">Profile a local dataset, inspect chart ideas, and optionally train a classification model.</p></div><span className="local-chip"><span className="online-dot" />Local processing</span></div>
          <div className={`drop-zone ${dragging ? "dragging" : ""}`} onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={handleDrop}>
            <div className="upload-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M12 16V4m0 0L7 9m5-5 5 5M5 15v4a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-4" /></svg></div>
            <h2>Drop a dataset to begin</h2><p>CSV or Excel workbook · up to 20 MB</p>
            <label className="button button-primary browse-button">Browse files<input className="visually-hidden" type="file" accept=".csv,.xlsx,.xlsm" onChange={handleInput} aria-label="Browse for a CSV or Excel dataset" /></label>
            <span className="drop-hint">or drag and drop here</span>
          </div>
          <div className="sample-row"><div><span className="sample-eyebrow">NO FILE HANDY?</span><h3>Try the bundled Titanic dataset</h3><p>891 rows · 12 columns · includes missing age and cabin values</p></div><button className="button button-secondary" onClick={() => void loadSample()} disabled={Boolean(busy)}>{busy === "sample" || busy === "analyse" ? <><span className="spinner" /> Loading sample</> : "Use local sample"}</button></div>
          <div className="privacy-callout"><span className="callout-icon" aria-hidden="true">i</span><p><strong>Local and private.</strong> The browser sends the selected file only to the DataLens service running on this computer. This demo does not upload it to a hosted service.</p></div>
        </>)}

        {step === 1 && bundle && <>
          <div className="heading-row"><div><h1>Understand your data</h1><p className="lead">Review the calculated profile and quality checks before exploring charts.</p></div><span className="view-pill">PROFILE VIEW</span></div>
          <div className="metrics-grid"><MetricCard label="Rows" value={fmt(bundle.summary.rows)} note="records in file"/><MetricCard label="Columns" value={fmt(bundle.summary.columns)} note="fields profiled" tone="violet"/><MetricCard label="Missing cells" value={fmt(columns.reduce((sum, column) => sum + column.missing_count, 0))} note="across all columns" tone="amber"/><MetricCard label="Duplicate rows" value={fmt(bundle.summary.duplicate_rows)} note="exact repeated records" tone="green"/></div>
          <div className="two-card-grid">
            <section className="panel-card"><div className="panel-heading"><div><h2>Data quality checks</h2><p>Findings calculated from this dataset</p></div><span className="count-badge">{bundle.analysis.quality_issues.length}</span></div>
              {bundle.analysis.quality_issues.length ? <ul className="finding-list">{bundle.analysis.quality_issues.slice(0, 6).map((issue, index) => <li key={`${issue.code}-${index}`}><span className={`finding-mark ${issue.severity.toLowerCase()}`} aria-hidden="true">!</span><div><strong>{issue.message}</strong>{issue.columns.length > 0 && <small>{issue.columns.join(", ")}</small>}</div><span className="finding-severity">{issue.severity}</span></li>)}</ul> : <div className="empty-inline"><span className="success-check">✓</span><p>No issues were found by the current checks.</p></div>}
              {bundle.analysis.cleaning_suggestions.length > 0 && <><div className="suggestion-strip"><span className="suggestion-star" aria-hidden="true">✦</span><span><strong>{bundle.analysis.cleaning_suggestions.length} reviewable suggestion{bundle.analysis.cleaning_suggestions.length === 1 ? "" : "s"}</strong><small>Suggestions do not change your source data.</small></span></div><div className="cleaning-suggestions"><div className="cleaning-heading"><strong>Preparation options</strong><span>REVIEW · NOT APPLIED</span></div>{bundle.analysis.cleaning_suggestions.slice(0, 4).map((suggestion, index) => <article className="cleaning-option" key={`${suggestion.column ?? "dataset"}-${suggestion.issue}-${index}`}><div className="cleaning-option-top"><span>{suggestion.column ?? "Dataset"}</span><strong>{suggestion.recommended_action.replaceAll("_", " ")}</strong></div><p>{suggestion.reason}</p>{suggestion.alternatives.length > 0 && <small>Alternatives: {suggestion.alternatives.map((option) => option.replaceAll("_", " ")).join(" · ")}</small>}</article>)}{bundle.analysis.cleaning_suggestions.length > 4 && <p className="suggestions-overflow">+ {bundle.analysis.cleaning_suggestions.length - 4} more suggestions available to review.</p>}</div></>}
            </section>
            <section className="panel-card"><div className="panel-heading"><div><h2>Column profile</h2><p>Type and missingness by field</p></div><span className="mini-label">{columns.length} FIELDS</span></div><div className="profile-list">{columns.slice(0, 8).map((column) => <div className="profile-row" key={column.name}><div className="profile-name"><strong title={column.name}>{column.name}</strong><span>{column.kind}</span></div><span className="dtype-chip">{column.source_dtype}</span><div className="missing-bar" role="img" aria-label={`${column.name}: ${pct(column.missing_count, bundle.summary.rows)} missing`}><span style={{ width: `${bundle.summary.rows ? column.missing_count / bundle.summary.rows * 100 : 0}%` }} /></div><span className="missing-pct">{pct(column.missing_count, bundle.summary.rows)}</span></div>)}</div>{columns.length > 8 && <p className="table-foot">Showing first 8 of {columns.length} columns in this view.</p>}</section>
          </div>
          <section className="panel-card preview-card"><div className="panel-heading"><div><h2>Data preview</h2><p>First {bundle.preview.length} rows from {bundle.filename}</p></div><span className="mini-label">READ ONLY</span></div><div className="table-scroll"><table className="preview-table"><thead><tr>{columns.map((column) => <th key={column.name} scope="col">{column.name}</th>)}</tr></thead><tbody>{bundle.preview.slice(0, 5).map((row, index) => <tr key={index}>{columns.map((column) => <td key={column.name}>{displayValue(row[column.name])}</td>)}</tr>)}</tbody></table></div></section>
          {targetHint && <div className="target-preview"><span className="target-preview-mark" aria-hidden="true">T</span><div><strong>Candidate target for classification: {targetHint.name}</strong><p>{targetHint.reason} This is a name/type heuristic; confirm it in the training step.</p></div></div>}
          <div className="bottom-actions"><span className="muted-copy">Analysis is descriptive; suggestions are not applied automatically.</span><button className="button button-primary" onClick={() => moveTo(2)}>Review preparation <span aria-hidden="true">→</span></button></div>
        </>}

        {step === 2 && bundle && <>
          <div className="heading-row"><div><h1>Prepare a chart copy</h1><p className="lead">Choose how chart suggestions should handle missing values and columns. The original dataset stays unchanged.</p></div><span className="view-pill">OPTIONAL · REVERSIBLE</span></div>
          <div className="privacy-callout prep-safety"><span className="callout-icon" aria-hidden="true">i</span><p><strong>These edits prepare a copy for charts.</strong> Training reads the original dataset. Duplicate handling and imputer strategy choices carry over, while imputation values are fitted inside training folds to protect the held-out data.</p></div>
          <section className="panel-card prep-card"><div className="panel-heading"><div><h2>Missing values</h2><p>Choose a chart-copy action. Imputer strategies also guide training; “Leave unchanged” uses the recommended training default.</p></div><span className="count-badge">{missingSuggestions.length}</span></div>
            {missingSuggestions.length ? <div className="prep-options">{missingSuggestions.map((suggestion) => {
              const name = suggestion.column as string;
              const column = columns.find((item) => item.name === name);
              const numeric = column?.kind === "numeric";
              const choice = preparation.exclude_columns.includes(name) ? "exclude" : numeric ? (preparation.numeric_imputers[name] ?? "skip") : (preparation.categorical_imputers[name] ?? "skip");
              return <article className="prep-option" key={name}><div className="prep-option-info"><strong>{name}</strong><span>{fmt(column?.missing_count ?? 0)} missing · {column?.kind ?? "unknown"}</span><small>{suggestion.reason}</small></div><label className="prep-select-label" htmlFor={`prep-${encodeURIComponent(name)}`}>Action</label><select id={`prep-${encodeURIComponent(name)}`} className="select-control prep-select" value={choice} onChange={(event) => {
                const value = event.target.value;
                setPreparedBundle(null); setChartDataView("original");
                setPreparation((previous) => {
                  const next: PreparationOptions = { ...previous, numeric_imputers: { ...previous.numeric_imputers }, categorical_imputers: { ...previous.categorical_imputers }, exclude_columns: previous.exclude_columns.filter((item) => item !== name) };
                  delete next.numeric_imputers[name]; delete next.categorical_imputers[name];
                  if (value === "exclude") next.exclude_columns.push(name);
                  else if (value !== "skip" && numeric) next.numeric_imputers[name] = value;
                  else if (value !== "skip") next.categorical_imputers[name] = value;
                  return next;
                });
              }}><option value="skip">Leave unchanged</option>{numeric ? <><option value="median">Median · recommended</option><option value="mean">Mean</option></> : <><option value="constant">Create “missing” category · recommended</option><option value="most_frequent">Most frequent value</option></>}<option value="exclude">Exclude this column</option></select></article>;
            })}</div> : <div className="empty-inline"><span className="success-check">✓</span><p>No missing-value suggestions for this dataset.</p></div>}
          </section>
          {bundle.summary.duplicate_rows > 0 && <label className="check-row prep-check"><input type="checkbox" checked={preparation.drop_duplicates} onChange={(event) => { setPreparedBundle(null); setChartDataView("original"); setPreparation((previous) => ({ ...previous, drop_duplicates: event.target.checked })); }}/><span><strong>Remove {fmt(bundle.summary.duplicate_rows)} exact duplicate rows</strong><small>Recommended: this one choice applies to the chart copy and removes repeats before the model split.</small></span></label>}
          {exclusionSuggestions.length > 0 && <section className="panel-card prep-card"><div className="panel-heading"><div><h2>Columns to review</h2><p>Potential identifiers or high-cardinality text may be excluded from the chart copy.</p></div><span className="count-badge">{exclusionSuggestions.length}</span></div><div className="exclude-list">{exclusionSuggestions.map((suggestion) => { const name = suggestion.column as string; return <label key={name} className="exclude-item prep-exclude"><input type="checkbox" checked={preparation.exclude_columns.includes(name)} onChange={(event) => { setPreparedBundle(null); setChartDataView("original"); setPreparation((previous) => ({ ...previous, exclude_columns: event.target.checked ? [...new Set([...previous.exclude_columns, name])] : previous.exclude_columns.filter((item) => item !== name) })); }}/><span><strong>{name}</strong><small>{suggestion.reason}</small></span><span className="recommended-tag">RECOMMENDED</span></label>; })}</div></section>}
          {preparedBundle?.cleaning_summary && <section className="prepared-summary"><div className="prepared-summary-top"><span className="success-check">✓</span><div><strong>Prepared chart copy is ready</strong><p>These row and column edits apply to charting; training uses the original dataset with the shared duplicate choice and fold-safe imputation strategies.</p></div></div><div className="prepared-stats"><span><strong>{fmt(preparedBundle.cleaning_summary.prepared_rows)}</strong> rows for charts</span><span><strong>{fmt(preparedBundle.cleaning_summary.missing_values_filled)}</strong> values filled for charts</span><span><strong>{fmt(preparedBundle.cleaning_summary.duplicate_rows_removed)}</strong> duplicates removed</span><span><strong>{preparedBundle.cleaning_summary.columns_removed.length}</strong> columns excluded from charts</span></div><div className="table-scroll"><table className="preview-table"><thead><tr>{preparedBundle.analysis.columns.map((column) => <th key={column.name} scope="col">{column.name}</th>)}</tr></thead><tbody>{preparedBundle.preview.slice(0, 3).map((row, index) => <tr key={index}>{preparedBundle.analysis.columns.map((column) => <td key={column.name}>{displayValue(row[column.name])}</td>)}</tr>)}</tbody></table></div></section>}
          <div className="bottom-actions"><button className="button button-secondary" onClick={() => { setChartDataView("original"); moveTo(3); }}>Skip chart preparation</button><div className="prep-actions"><button className="button button-primary" onClick={() => void applyPreparation()} disabled={Boolean(busy)}>{busy === "prepare" ? <><span className="spinner light"/> Preparing copy…</> : preparedBundle ? "Reapply selected changes" : "Apply to a working copy"}</button>{preparedBundle && <button className="button button-secondary" onClick={() => moveTo(3)}>Continue to charts <span aria-hidden="true">→</span></button>}</div></div>
        </>}

        {step === 3 && bundle && <>
          <div className="heading-row"><div><h1>Explore chart ideas</h1><p className="lead">Every recommendation is available below. Choose a data view, then filter by chart type.</p></div><span className="view-pill">{chartBundle?.ranked_charts.length ?? 0} IDEAS</span></div>
          <div className="chart-controls"><div className="dataset-toggle" role="group" aria-label="Chart data source"><button className={chartDataView === "original" ? "selected" : ""} aria-pressed={chartDataView === "original"} onClick={() => { setChartDataView("original"); setChart(null); setChartTypeFilter("all"); }}>Original data</button><button className={chartDataView === "prepared" ? "selected" : ""} aria-pressed={chartDataView === "prepared"} disabled={!preparedBundle} onClick={() => { setChartDataView("prepared"); setChart(null); setChartTypeFilter("all"); }}>Prepared copy{preparedBundle ? "" : " · not ready"}</button></div>
            <div className="chart-type-filters" role="group" aria-label="Filter chart ideas"><button className={chartTypeFilter === "all" ? "selected" : ""} aria-pressed={chartTypeFilter === "all"} onClick={() => setChartTypeFilter("all")}>All ({chartBundle?.ranked_charts.length ?? 0})</button>{Object.entries(chartTypeCounts).map(([type, count]) => <button key={type} className={chartTypeFilter === type ? "selected" : ""} aria-pressed={chartTypeFilter === type} onClick={() => setChartTypeFilter(type)}>{type === "bar" ? "Count bars" : type} ({count})</button>)}</div>
          </div>
          {Object.keys(chartTypeCounts).length === 1 && chartTypeCounts.bar && <div className="chart-availability"><strong>Why are only count charts available?</strong><p>DataLens detected categorical or low-cardinality fields, so bar charts are the supported suggestions for this view. Histograms and scatter plots need continuous numeric columns; line charts need a date column and a numeric measure. A prepared copy can remove missing values and rows, but it does not invent or recast column types.</p></div>}
          {visibleChartIdeas.length ? <div className="charts-layout"><div className="chart-ideas" aria-label={`${visibleChartIdeas.length} visible chart ideas`}>{visibleChartIdeas.map((idea) => <button className={`chart-idea ${chart?.chart.title === idea.title && chartSource === chartDataView ? "chosen" : ""}`} key={`${idea.number}-${idea.title}`} onClick={() => void renderChart(idea.number)} disabled={Boolean(busy)}><span className="chart-icon" aria-hidden="true">{idea.chart_type === "histogram" ? "▥" : idea.chart_type === "scatter" ? "⠿" : idea.chart_type === "line" ? "⌁" : "▤"}</span><span className="idea-copy"><strong>{idea.title}</strong><small>{idea.chart_type} · {idea.columns.join(" × ")}</small><span>{idea.reason}</span></span><span className="idea-action">{busy === `chart-${idea.number}` ? <span className="spinner" /> : "Render →"}</span></button>)}</div>
              <div className="chart-stage">{chart && chartSource === chartDataView ? <><div className="panel-heading chart-stage-head"><div><h2>{chart.chart.title}</h2><p>{fmt(chart.chart.plotted_rows)} plotted · {fmt(chart.chart.excluded_rows)} excluded</p></div><span className="view-pill">{chartSource === "prepared" ? "PREPARED COPY" : "ORIGINAL DATA"}</span></div><ChartPreview bundle={chart}/><p className="chart-method"><strong>How values were prepared:</strong> {chart.chart.transformation}</p></> : <div className="chart-placeholder"><div className="placeholder-graphic" aria-hidden="true"><span/><span/><span/><span/><span/><span/></div><h2>Select a chart idea</h2><p>Rendering from the <strong>{chartDataView === "prepared" ? "prepared copy" : "original dataset"}</strong>. DataLens will show the plotted values and transformation.</p></div>}</div>
            </div> : <div className="empty-state"><span className="empty-symbol">∅</span><h2>No chart ideas in this view</h2><p>Switch to the original dataset or review the preparation choices to bring back supported columns.</p></div>}
          <div className="bottom-actions"><span className="muted-copy">Priority is an ordering aid, not a confidence score. Chart calculations use the selected data view.</span><button className="button button-primary" onClick={() => moveTo(4)}>Continue to training <span aria-hidden="true">→</span></button></div>
        </>}

        {step === 4 && bundle && <>
          <div className="heading-row"><div><h1>Configure a training run</h1><p className="lead">Choose a classification target and review preprocessing. DataLens evaluates on a held-out split.</p></div><span className="view-pill">{HOSTED_DEMO ? "TITANIC CLASSIFICATION" : "LOCAL CLASSIFICATION"}</span></div>
          <form onSubmit={submitTraining}>
            <div className="train-grid">
              <section className="panel-card form-card"><div className="panel-heading"><div><h2>Prediction setup</h2><p>Target and model-selection method</p></div><span className="count-badge">01</span></div>
                {targetHint ? <div className="target-hint-card"><span className="target-hint-label">SUGGESTED TARGET · NAME HEURISTIC</span><strong>{targetHint.name}</strong><p>{targetHint.reason} Confirm that this is the outcome you intend to predict.</p>{target !== targetHint.name && <button type="button" className="text-button" onClick={() => setTarget(targetHint.name)}>Use {targetHint.name}</button>}</div> : <div className="target-hint-card neutral"><span className="target-hint-label">NO TARGET SUGGESTED</span><p>Choose a labelled outcome manually. DataLens suggests a target only when a supported column name looks like a common label field.</p></div>}
                <label className="field-label" htmlFor="target-select">What should the model predict?<span className="required-mark">*</span></label><select id="target-select" className="select-control" value={target} onChange={(event) => setTarget(event.target.value)} required><option value="">Choose a target column</option>{targetCandidates.map((column) => <option key={column.name} value={column.name}>{column.name} · {column.kind} · {column.unique_count} classes</option>)}</select><p className="field-hint">Choose a labelled outcome with 2–20 observed classes. The target is excluded from model inputs automatically.</p>
                <label className="field-label" htmlFor="model-select">Model selection</label><select id="model-select" className="select-control" value={model} onChange={(event) => setModel(event.target.value)}><option value="auto">Automatic (compare logistic regression and random forest)</option><option value="logistic_regression">Logistic regression</option><option value="random_forest">Random forest</option></select><p className="field-hint">Automatic selection uses macro F1 on training-only cross-validation.</p>
                <label className="field-label" htmlFor="scaler-select">Numeric scaler</label><select id="scaler-select" className="select-control" value={scaler} onChange={(event) => setScaler(event.target.value)}><option value="standard">Standard scaling (recommended for logistic regression)</option><option value="minmax">Min–max scaling</option><option value="robust">Robust scaling</option><option value="none">No scaling</option></select><p className="field-hint">Scaling is fitted inside the training pipeline; random forest does not use it.</p>
              </section>
              <section className="panel-card form-card"><div className="panel-heading"><div><h2>Training data preparation</h2><p>Model-specific handling and feature review</p></div><span className="count-badge">02</span></div>
                {bundle.summary.duplicate_rows > 0 && <div className="training-scope-note"><strong>{preparation.drop_duplicates ? `${fmt(bundle.summary.duplicate_rows)} duplicate rows will be removed` : `${fmt(bundle.summary.duplicate_rows)} duplicate rows will be kept`}</strong><p>This follows the single choice on Prepare. Removal happens before the train/test split.</p></div>}
                <div className="training-imputers"><div className="subsection-heading"><strong>Training-safe missing values</strong><span>{missingTrainingColumns.length ? `${missingTrainingColumns.length} feature${missingTrainingColumns.length === 1 ? "" : "s"}` : "none"}</span></div>
                  {missingTrainingColumns.length ? <><p className="field-hint training-explanation">Strategy choices from Prepare are reused. Imputation values are learned inside each training fold; the chart copy itself is never used for fitting.</p><div className="imputer-summary-list">{missingTrainingColumns.map((column) => <div className="imputer-summary-row" key={column.name}><span><strong>{column.name}</strong><small>{fmt(column.missing_count)} missing · {column.kind}</small></span><span><strong>{trainingImputerChoice(column)}</strong><small>{trainingImputerSource(column)}</small></span></div>)}</div>
                    <details className="advanced-imputers"><summary>Advanced: override a training strategy</summary><div className="advanced-imputer-list">{missingTrainingColumns.map((column) => { const numeric = column.kind === "numeric"; const overrides = numeric ? trainingImputerOverrides.numeric : trainingImputerOverrides.categorical; const currentOverride = overrides[column.name] ?? "follow"; return <label className="advanced-imputer-row" key={column.name}><span>{column.name}</span><select className="select-control" aria-label={`Training imputer for ${column.name}`} value={currentOverride} onChange={(event) => { const value = event.target.value; setTrainingImputerOverrides((previous) => { if (numeric) { const next = { ...previous, numeric: { ...previous.numeric } }; if (value === "follow") delete next.numeric[column.name]; else next.numeric[column.name] = value as "mean" | "median"; return next; } const next = { ...previous, categorical: { ...previous.categorical } }; if (value === "follow") delete next.categorical[column.name]; else next.categorical[column.name] = value as "constant" | "most_frequent"; return next; }); }}><option value="follow">Follow Prepare / default ({trainingImputerChoice(column)})</option>{numeric ? <><option value="median">Median</option><option value="mean">Mean</option></> : <><option value="constant">Separate missing category</option><option value="most_frequent">Most frequent</option></>}</select></label>; })}</div></details>
                  </> : <p className="field-hint">No predictor columns have missing values. Rows without a target label are handled separately.</p>}
                </div>
                <div className="exclude-section training-feature-section"><p className="field-label">Feature recommendations <span className="optional-mark">review before training</span></p><p className="field-hint">DataLens highlights likely identifiers, high-cardinality text, and unusable columns. Recommended exclusions start selected; clear a box to keep a supported feature.</p>
                  {trainingExclusionSuggestions.length ? <div className="exclude-list training-recommendation-list">{trainingExclusionSuggestions.map((suggestion) => { const name = suggestion.column as string; const column = columns.find((item) => item.name === name); const canInclude = canIncludeFeatureOverride(column); const checked = excluded.includes(name); return <label key={`${name}-${suggestion.issue}`} className={`exclude-item training-recommendation ${!canInclude ? "locked" : ""}`}><input type="checkbox" checked={checked} disabled={!canInclude} onChange={(event) => decideRecommendedFeature(name, event.target.checked)}/><span><strong>{name}</strong><small>{suggestion.reason}{!canInclude ? " The current trainer cannot use this feature type or category count." : ""}</small></span><span className={`recommended-tag ${checked ? "" : "retained-tag"}`}>{!canInclude ? "REQUIRED" : checked ? "RECOMMENDED" : "KEPT"}</span></label>; })}</div> : <div className="empty-inline feature-empty"><span className="success-check">✓</span><p>No feature exclusions were recommended for this dataset.</p></div>}
                  {otherFeatureCandidates.length > 0 && <details className="other-features"><summary>Other supported features · optional manual exclusions ({otherFeatureCandidates.length})</summary><div className="exclude-list">{otherFeatureCandidates.map((column) => <label key={column.name} className="exclude-item"><input type="checkbox" checked={excluded.includes(column.name)} onChange={() => toggleExcluded(column.name)}/><span>{column.name}</span><small>{column.kind}</small></label>)}</div></details>}
                </div>
              </section>
            </div>
            {error && <div className="inline-error" role="alert"><span aria-hidden="true">!</span><div><strong>Training needs attention</strong><p>{error}</p></div></div>}
            <div className="bottom-actions"><span className="muted-copy">A fixed random seed makes this run repeatable.</span><button className="button button-primary" type="submit" disabled={!target || Boolean(busy)}>{busy === "train" ? <><span className="spinner light"/> Training models…</> : <>Train and view results <span aria-hidden="true">→</span></>}</button></div>
          </form>
        </>}

        {step === 5 && training && <>
          <div className="heading-row"><div><h1>Training results</h1><p className="lead">Held-out metrics are measured on rows not used to fit or select the pipeline.</p></div><span className="result-chip"><span className="success-check">✓</span> RUN COMPLETE</span></div>
          <div className="result-banner"><div><span className="result-eyebrow">SELECTED CLASSIFIER</span><h2>{training.result.model.replaceAll("_", " ")}</h2><p>{training.result.target} · {fmt(training.result.train_rows)} train rows · {fmt(training.result.test_rows)} held-out rows</p></div><span className="model-glyph" aria-hidden="true">ML</span></div>
          <div className="metrics-grid result-metrics">{Object.entries(training.result.test_metrics).map(([name, value]) => <MetricCard key={name} label={name.replaceAll("_", " ")} value={`${(value * 100).toFixed(1)}%`} note="held-out test set" tone={name === "f1_macro" ? "violet" : name === "balanced_accuracy" ? "amber" : "blue"}/>)}</div>
          <section className="panel-card result-card"><div className="panel-heading"><div><h2>Class-level performance</h2><p>Recall and F1 per observed target class</p></div><span className="mini-label">MACRO F1: {(training.result.test_metrics.f1_macro * 100).toFixed(1)}%</span></div><div className="table-scroll"><table className="diagnostic-table"><thead><tr><th scope="col">Class</th><th scope="col">Train rows</th><th scope="col">Test rows</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th></tr></thead><tbody>{training.result.class_diagnostics.per_class.map((item, index) => <tr key={`${item.label}-${index}`}><th scope="row">{String(item.label)}</th><td>{training.result.class_diagnostics.train_support[index]}</td><td>{item.support}</td><td>{item.precision.toFixed(3)}</td><td>{item.recall.toFixed(3)}</td><td>{item.f1.toFixed(3)}</td></tr>)}</tbody></table></div></section>
          <section className="panel-card result-card"><div className="panel-heading"><div><h2>Confusion matrix</h2><p>Cell values count held-out examples</p></div><span className="mini-label">ACTUAL × PREDICTED</span></div><ConfusionMatrix diagnostics={training.result.class_diagnostics}/></section>
          {training.result.warnings.length > 0 && <section className="review-box"><strong>Review before interpreting</strong><ul>{training.result.warnings.slice(0, 4).map((warning, index) => <li key={index}>{warning}</li>)}</ul></section>}
          <section className="download-card"><div><h2>Save this run</h2><p>Download the fitted pipeline and its JSON run report.</p></div><RunDownloads training={training} /></section>
          <div className="bottom-actions"><span className="muted-copy">Load model artifacts from trusted sources.</span><button className="button button-secondary" onClick={() => { setTraining(null); setStep(4); }}>Adjust and retrain</button></div>
        </>}

        {!bundle && step > 0 && <div className="empty-state"><h2>Load a dataset first</h2><p>{HOSTED_DEMO ? "Return to the sample step to load Titanic." : "Return to Upload to profile a local CSV or Excel workbook."}</p><button className="button button-primary" onClick={() => moveTo(0)}>{HOSTED_DEMO ? "Back to sample" : "Back to upload"}</button></div>}
        {error && step !== 4 && <div className="inline-error" role="alert"><span aria-hidden="true">!</span><div><strong>We couldn’t complete that step</strong><p>{error}</p><button className="text-button" onClick={() => setError("")}>Dismiss</button></div></div>}
        </div>
      </section>
      <aside className="recommendation-panel"><div className="recommendation-top"><span className="sparkle" aria-hidden="true">✦</span><span className="rail-label">DATALENS RECOMMENDS</span></div><h2>{step === 0 ? (HOSTED_DEMO ? "Start with Titanic" : "Begin with a local file") : step === 1 ? "Review data quality" : step === 2 ? "Choose chart preparation" : step === 3 ? "Explore supported charts" : step === 4 ? "Confirm the target" : "Interpret with care"}</h2><p>{activeSuggestion}</p><div className="why-card"><span>WHY THIS STEP?</span><p>{step === 0 ? (HOSTED_DEMO ? "The Python service profiles and trains on the same bundled sample each time." : "DataLens runs its profiling and model workflow through a Python service on your machine.") : step === 1 ? "Missing cells, repeated rows, and column types can influence which charts or training choices make sense." : step === 2 ? "The chart copy is separate. Your duplicate decision and chosen imputer strategies also guide the training pipeline, which learns fill values inside its training folds." : step === 3 ? "Chart types are suggested from the detected data types. The list shows every supported idea, not just the first few." : step === 4 ? "The target defines what the classifier learns. Review feature exclusions and confirm the name-based target suggestion." : "Test scores summarize one fixed split. Review per-class results, warnings, and the data context."}</p></div>
        {step < 5 && <div className="next-step"><span className="rail-label">UP NEXT</span><strong>{STEPS[step + 1]}</strong><p>{step === 0 ? "Profile rows, columns, missing values, and duplicates." : step === 1 ? "Choose chart actions and shared duplicate/imputer settings." : step === 2 ? "Render chart ideas from original or prepared data." : step === 3 ? "Confirm a target and review training recommendations." : "Inspect held-out metrics and save artifacts."}</p></div>}
        <div className="engine-status"><span className={`status-led ${apiReady ? "online" : ""}`} /><span><strong>{apiReady ? "Python engine" : "Python API not connected"}</strong><small>{apiReady ? (HOSTED_DEMO ? "Hosted demo ready" : "Ready on this machine") : (HOSTED_DEMO ? "Try again shortly" : "Start the FastAPI service to continue")}</small></span></div>
        <div className="suggestion-meta"><span>DataLens core</span><span>{HOSTED_DEMO ? "v0.1 · Titanic demo" : "v0.1 · local demo"}</span></div>
      </aside>
    </div>
    {busy && <div className="loading-overlay" role="status" aria-live="polite"><span className="spinner large"/><strong>{busy === "train" ? "Training and evaluating models" : busy === "prepare" ? "Preparing a working copy" : busy === "analyse" || busy === "sample" ? "Profiling your dataset" : "Rendering chart"}</strong><span>This may take a moment on larger data.</span></div>}
    <footer className="app-footer"><span>{HOSTED_DEMO ? "DataLens · hosted Titanic demo" : "DataLens · local data workspace"}</span><span>Analysis is descriptive. Review results before making decisions.</span></footer>
  </main>;
}
