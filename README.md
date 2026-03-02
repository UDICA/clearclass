# ClearClass

**Binary classification with uncertainty you can actually use.**

Your model says 60% churn risk. But does it *know* that, or is it guessing?

---

## The Problem

Machine learning classifiers produce point predictions. Even when they output "probabilities," those numbers come with no indication of confidence. A model might say Customer A has 60% churn risk and Customer B has 61% churn risk, but Customer A's estimate might be rock-solid — based on patterns the model has seen hundreds of times — while Customer B's estimate is essentially a coin flip, because the model has almost no data on that profile.

Without uncertainty quantification, teams treat both predictions identically. They allocate retention budgets, approve credit applications, prioritize leads, and make clinical decisions based on numbers that carry wildly different levels of confidence.

## What ClearClass Does

ClearClass takes any binary classification dataset with numerical features and fits a fully Bayesian Gaussian Process classifier. Instead of giving you a single predicted class or a dubious "probability," it gives you the **full predictive distribution** for every observation — telling you not just *what* the model predicts, but *how much it knows*.

Upload a CSV. Get back predictions where every observation has its own posterior distribution, credible intervals, and an honest measure of how uncertain the model is. Sort by uncertainty to find the observations where the model is guessing. Set a decision threshold and see exactly how many predictions fall in the uncertain zone.

No API keys. No LLM. Pure Bayesian inference.

## Quick Start

```bash
git clone https://github.com/your-username/clearclass.git
cd clearclass
docker compose up
```

Open [http://localhost:3000](http://localhost:3000) and click **Load Demo Data** to start exploring with the sample churn dataset. No configuration needed — the demo runs out of the box.

The sample dataset contains 800 synthetic customer records with 6 numerical features and a binary churn target. It's designed with non-linear patterns and data-sparse regions that naturally produce high-uncertainty predictions, making the uncertainty story immediately visible.

## Example Walkthrough

### 1. Upload and Column Detection

Load the demo churn dataset (or upload your own CSV). ClearClass auto-detects column types: numerical columns are kept as features, non-numerical columns are dropped, and the binary target column is identified. You get a clear summary of what was kept, what was dropped, and why.

The demo dataset keeps all 6 features (`tenure_months`, `monthly_spend`, `support_tickets`, `usage_frequency`, `satisfaction_score`, `days_since_last_activity`) and uses `churned` as the target.

### 2. Observation View

Select any individual observation and see its full posterior predictive distribution as a density plot over [0, 1]. The 50%, 80%, and 95% credible intervals are marked directly on the plot. A tight distribution means the model is confident; a wide one means it's uncertain.

Compare two customers both predicted at ~60% churn risk. One might have a tight credible interval [0.55, 0.65] — the model has seen this profile many times. Another might have a wide interval [0.30, 0.85] — the model is guessing. Same point prediction, completely different confidence levels.

### 3. Uncertainty Explorer

The sortable observation table ranks every prediction by uncertainty (widest credible intervals first). This is where the business value becomes obvious: the observations at the top are the ones where the model knows the least. These are the customers worth investigating further, the credit applications that need manual review, the patients who need a second opinion.

### 4. Threshold Analysis

Set a decision threshold (e.g., 0.5 for churn intervention) and immediately see how many observations fall in the high-uncertainty zone — where the credible interval straddles the threshold. An interactive slider lets you adjust the threshold and watch the counts update in real time. If 15% of your flagged customers have credible intervals spanning the threshold, your intervention strategy needs to account for that.

### 5. Feature Relevance

The ARD (Automatic Relevance Determination) kernel learns one length-scale per feature. Shorter length-scale means the function varies more rapidly along that dimension — i.e., the feature matters more. ClearClass displays the posterior distributions of these length-scales, giving you not just a feature ranking but the *uncertainty on that ranking*.

## Using Your Own Data

Upload any CSV file that meets these requirements:

- **Binary target column**: A column containing exactly two unique values (0 and 1)
- **At least one numerical feature**: Columns with numeric values (integers or floats)
- **At least 10 observations**: The minimum for meaningful GP inference

Non-numerical columns are automatically detected and dropped with an explanation. Missing values in kept columns will cause validation to fail — clean your data first.

ClearClass standardizes all features internally before fitting (critical for kernel behavior), so you don't need to preprocess your data.

## How It Works

### Gaussian Process Classification

Instead of learning a fixed set of weights (like logistic regression) or building a tree structure, a Gaussian Process learns a *function* directly. It places a prior distribution over the space of all possible functions and uses the observed data to compute a posterior distribution over functions that are consistent with the evidence. The result: for any new input, you get not a single prediction but a full distribution of plausible predictions.

### Bayesian Inference

ClearClass uses MCMC sampling (the NUTS sampler in STAN) to draw from the full posterior distribution. Each MCMC sample represents one plausible set of model parameters and one plausible set of predictions. Across thousands of samples, you get the complete posterior predictive distribution — the principled, coherent uncertainty estimate that comes from treating inference as a probability problem rather than an optimization problem.

### Per-Observation Uncertainty

Every observation gets its own posterior distribution over P(y=1 | x). The width of that distribution depends on how much data the model has seen in that region of feature space. Dense regions produce tight distributions (confident predictions). Sparse regions produce wide distributions (uncertain predictions). This is the core of what makes Bayesian classification useful for decisions.

### Automatic Relevance Determination

The squared exponential kernel uses one length-scale parameter per feature. During inference, the model learns which features matter: informative features get short length-scales (the function changes rapidly along that dimension), while irrelevant features get long length-scales (the function is essentially flat). This gives you principled feature importance with full posterior uncertainty — not just a ranking, but how confident the model is in that ranking.

## Full GP vs HSGP

ClearClass implements two versions of the Gaussian Process classifier:

### Full GP (N < 1,000)

The exact Gaussian Process with full covariance matrix computation. This is the gold standard — no approximation, exact posterior inference. The cost is O(N^3) for the Cholesky decomposition, which makes it infeasible for large datasets but perfect for datasets under 1,000 observations.

### HSGP (N >= 1,000)

The Hilbert Space approximate Gaussian Process, following [Riutort-Mayol et al. (2023)](https://doi.org/10.1007/s11222-022-10167-2). Approximates the GP kernel via a truncated series of eigenfunctions of the Laplacian on a bounded domain. The cost scales linearly with N instead of cubically. Uses an additive decomposition (M * D basis functions instead of M^D) to keep the parameter count manageable in higher dimensions.

### Model Selection

| Dataset Size | Default Method | Comparison Available |
|---|---|---|
| N < 1,000 | Full GP | Yes — run both and compare |
| N >= 1,000 | HSGP | No — full GP is infeasible |

### Comparison Mode

For datasets under 1,000 observations, enable comparison mode to fit both the full GP and HSGP on the same data. ClearClass compares per-observation predictive distributions between the two methods and reports approximation quality metrics (RMSE of posterior means, credible interval overlap). This builds trust in the HSGP before you apply it to larger datasets where the full GP isn't an option.

## Configuration

All settings are configurable via environment variables with the `CLEARCLASS_` prefix. Copy `.env.example` to `.env` and adjust as needed. The defaults are tuned for local development — the application runs without any configuration.

| Variable | Default | Description |
|---|---|---|
| `CLEARCLASS_HOST` | `0.0.0.0` | API server bind address |
| `CLEARCLASS_PORT` | `8000` | API server port |
| `CLEARCLASS_CORS_ORIGINS` | `["http://localhost:3000","http://localhost:5173"]` | Allowed CORS origins |
| `CLEARCLASS_UPLOAD_DIR` | `./uploads` | Directory for uploaded files |
| `CLEARCLASS_MAX_UPLOAD_SIZE_MB` | `50` | Maximum upload file size (MB) |
| `CLEARCLASS_MCMC_CHAINS` | `4` | Number of MCMC chains |
| `CLEARCLASS_MCMC_WARMUP` | `1000` | Warmup iterations per chain |
| `CLEARCLASS_MCMC_SAMPLES` | `1000` | Post-warmup draws per chain |
| `CLEARCLASS_MCMC_THREADS_PER_CHAIN` | `1` | Within-chain parallelism threads |
| `CLEARCLASS_HSGP_BASIS_FUNCTIONS` | `20` | HSGP basis functions per dimension |
| `CLEARCLASS_TRAIN_SPLIT` | `0.8` | Train/test split ratio |

## API Endpoints

All endpoints are under the `/api` prefix.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/upload` | Upload a CSV dataset with target column |
| `GET` | `/api/demo/load` | Load the sample churn dataset |
| `POST` | `/api/fit` | Start model fitting (returns job ID) |
| `GET` | `/api/fit/{job_id}/status` | Poll fitting job status |
| `GET` | `/api/results/{job_id}/predictions` | Per-observation predictions with credible intervals |
| `GET` | `/api/results/{job_id}/diagnostics` | MCMC diagnostics (Rhat, ESS, divergences) |
| `GET` | `/api/results/{job_id}/feature-relevance` | ARD length-scale posteriors and feature ranking |
| `GET` | `/api/results/{job_id}/comparison` | Full GP vs HSGP comparison (comparison mode only) |
| `GET` | `/api/export/{job_id}/csv` | Download predictions as CSV |
| `GET` | `/api/export/{job_id}/markdown` | Download model summary as markdown |
| `GET` | `/api/health` | Health check |

## Tech Stack

**Backend**
- Python 3.11
- STAN via CmdStanPy — hand-written `.stan` models for full GP and HSGP classifiers
- FastAPI + Uvicorn
- pandas, NumPy, scikit-learn (preprocessing only)
- ArviZ (posterior diagnostics and summaries)
- Pydantic (API schemas and configuration)

**Frontend**
- React 19 with TypeScript
- Vite
- Tailwind CSS + shadcn/ui
- D3.js (density plots, credible interval visualizations, ridge plots)
- TanStack Table (sortable, filterable observation explorer)
- react-dropzone (file upload)

**Infrastructure**
- Docker + Docker Compose (two-service architecture)
- nginx (frontend serving + API proxy)
- CmdStan pre-compiled in the backend image for instant startup

## Methodology

For a detailed explanation of the statistical approach — GP classification, HSGP approximation, prior choices, ARD feature relevance, and diagnostic thresholds — see [docs/methodology.md](docs/methodology.md).

## License

MIT License. See [LICENSE](LICENSE).
