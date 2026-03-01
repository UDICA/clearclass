# Architecture

A concise technical overview of how ClearClass is structured and why.

## System Overview

ClearClass is a two-service application:

1. **Backend** (Python): FastAPI server that handles data ingestion, model fitting via CmdStanPy, posterior analysis, and result serving.
2. **Frontend** (TypeScript/React): Single-page application for data upload, fitting status, and interactive result exploration.

The services communicate via a REST API. The frontend is served by nginx, which also proxies `/api` requests to the backend. Docker Compose orchestrates both services.

```
Browser  -->  nginx (port 3000)  --/api-->  FastAPI (port 8000)  -->  CmdStanPy  -->  STAN
                 |
          static assets (React)
```

## Backend Architecture

### Application Layer

**FastAPI** with route modules organized by concern:

- `routes/upload.py` — CSV upload, column detection, validation, demo data loader
- `routes/model.py` — Fit requests, background job management, status polling
- `routes/results.py` — Predictions, diagnostics, feature relevance, comparison
- `routes/export.py` — CSV and markdown download

All request/response models are defined in `schemas.py` using Pydantic, ensuring strict validation at the API boundary.

### Data Layer

- `data/ingestion.py` — CSV parsing, column type detection, kept/dropped analysis
- `data/preprocessing.py` — Feature standardization (zero mean, unit variance) and stratified train/test split via scikit-learn
- `data/validation.py` — Input validation: binary target check, minimum row count, minimum feature count, missing value detection

### Model Layer

- `models/base.py` — Abstract base class defining the classifier interface (`fit`, `predict_train`, `predict_test`) and Pydantic result models (`FitResult`, `Predictions`)
- `models/gp_classifier.py` — Full GP classifier wrapping CmdStanPy
- `models/hsgp_classifier.py` — HSGP classifier wrapping CmdStanPy
- `models/comparison.py` — Runs both classifiers, compares predictive distributions, computes agreement metrics

Both classifiers implement the same ABC, making them interchangeable. The comparison module depends only on the base interface.

### Inference Layer

- `inference/predictive.py` — Extracts posterior predictive distributions from ArviZ InferenceData (means, medians, credible intervals, posterior samples)
- `inference/diagnostics.py` — Computes Rhat, ESS (bulk and tail), divergence counts from ArviZ, applies threshold-based warning logic
- `inference/feature_relevance.py` — Extracts ARD length-scale posteriors, ranks features by median length-scale

### STAN Models

Two hand-written `.stan` files in `src/stan/`:

- `gp_bernoulli.stan` — Full GP with Cholesky factorization, non-centered parameterization, conditional test predictions in `generated quantities`
- `hsgp_bernoulli.stan` — HSGP with spectral density weighting, additive decomposition, eigenfunction basis evaluated in `transformed data`

Both are pre-compiled at Docker build time. The compiled binaries sit next to the `.stan` files.

### State Management

In-memory stores (module-level dicts in `app.py`):

- `_datasets`: Maps `dataset_id` to the uploaded DataFrame, target column, and column analysis
- `_jobs`: Maps `job_id` to the full job state (status, method, predictions, diagnostics, etc.)

This is a deliberate choice for a single-server tool. There is no database, no Redis, no external state. The stores exist for the lifetime of the process. A production deployment that requires persistence or horizontal scaling would swap these for a proper store.

### Concurrency Model

CmdStanPy's `sample()` method blocks the calling thread for the duration of MCMC sampling (seconds to minutes). To keep the FastAPI event loop responsive during fitting:

1. The `/api/fit` endpoint creates a job entry with status `pending` and returns immediately (HTTP 202).
2. A daemon thread is launched to run the fitting job.
3. The frontend polls `/api/fit/{job_id}/status` to track progress.
4. When fitting completes, the thread writes results into the job dict and sets status to `completed`.

Threading (not asyncio) is used because CmdStanPy is CPU-bound and calls out to a compiled C++ binary. An asyncio executor would work but adds complexity with no benefit here.

## Frontend Architecture

### State-Based Routing

The application has three phases: **Upload**, **Fitting**, and **Results**. Rather than a client-side router (React Router, etc.), the app uses a simple state machine:

```
upload --> fitting --> results
```

The current phase is managed in `App.tsx` via React state. This keeps the navigation model trivial — there are no deep links, no URL parameters, and no back/forward concerns. The user flow is strictly linear: upload data, wait for fitting, explore results.

### Component Organization

```
components/
  Upload/       FileUpload, DataSummary, ConfigPanel
  Fitting/      FittingStatus, ChainDiagnostics
  Results/      ObservationView, PopulationView, UncertaintyExplorer,
                ThresholdAnalysis, FeatureRelevance, ComparisonView,
                ExportPanel, ResultsDashboard
  Layout/       Header, Sidebar, Footer
  ui/           shadcn/ui primitives (Button, Card, Badge, Table, Tabs, etc.)
```

### Visualization

**D3.js** for all statistical charts:

- Density plots for posterior distributions (ObservationView)
- Dot-and-interval plots for population-level predictions (PopulationView)
- Ridge plots for ARD length-scale posteriors (FeatureRelevance)
- Threshold slider with dynamic count overlays (ThresholdAnalysis)

D3 was chosen over higher-level charting libraries (Recharts, Chart.js) because the visualizations are bespoke statistical graphics that require fine-grained control over scales, axes, and rendering behavior. Generic bar/line chart libraries would require extensive workarounds to produce density plots and interval charts.

### Data Tables

**TanStack Table** powers the UncertaintyExplorer — a sortable, filterable table of all observations ranked by uncertainty. Sorting by credible interval width is the core interaction for identifying where the model is uncertain.

### State Management

React hooks only. No Zustand, no Redux, no external state library. The data flow is:

- `useUpload` — file upload state, dataset summary
- `useModelFitting` — job ID, polling loop, fitting status
- `useResults` — predictions, diagnostics, feature relevance, comparison data

Each hook manages its own fetch/cache logic. The application state is small enough that prop drilling and hook-local state are sufficient.

## Data Flow

```
1. Upload CSV
   Browser --> POST /api/upload --> validate --> analyze columns --> store DataFrame
   <-- dataset_id, column summary, stats

2. Configure and Fit
   Browser --> POST /api/fit {dataset_id, method, train_split, comparison_mode}
   <-- job_id (HTTP 202)

   Backend thread:
   preprocess (standardize, split) --> fit STAN model --> extract predictions
   --> extract diagnostics --> extract feature relevance --> store in job dict

3. Poll Status
   Browser --> GET /api/fit/{job_id}/status
   <-- {status, progress, warnings}

4. Fetch Results
   Browser --> GET /api/results/{job_id}/predictions
   Browser --> GET /api/results/{job_id}/diagnostics
   Browser --> GET /api/results/{job_id}/feature-relevance
   Browser --> GET /api/results/{job_id}/comparison (if comparison mode)

5. Export
   Browser --> GET /api/export/{job_id}/csv
   Browser --> GET /api/export/{job_id}/markdown
```

## Key Design Decisions

**In-memory stores instead of a database.** ClearClass is a single-server tool, not a multi-tenant platform. Module-level dicts are the simplest state management that works. Adding a database would increase deployment complexity without adding value for the intended use case.

**Threading instead of async/multiprocessing.** CmdStanPy calls a compiled binary — it releases the GIL during the actual computation. A background thread keeps the event loop responsive without the overhead of process pools or the complexity of async executors.

**No client-side router.** The user flow is strictly linear (upload, fit, explore). A router library would add a dependency for a feature the application doesn't need. Phase transitions are state changes in `App.tsx`.

**D3 instead of Recharts/Chart.js.** The charts in ClearClass are specialized statistical graphics (density plots, interval plots, ridge plots) that don't map to standard chart types. D3 gives full control over the rendering, which is necessary for these visualizations. The trade-off is more code per chart, but the result is exactly the right graphic for the data.

**Additive HSGP instead of product kernel.** The product kernel would require M^D basis functions, which is infeasible beyond 2-3 dimensions. The additive decomposition uses M * D basis functions and captures independent non-linear effects per feature. Cross-feature interactions are lost, but this is an acceptable trade-off for datasets with more than a few features.

**Pre-compiled STAN models in Docker.** STAN model compilation takes 30-60 seconds. Compiling at build time means the container starts instantly and the first fit request doesn't incur a compilation delay.
