"""Tests for the FastAPI backend API.

Tests use httpx AsyncClient to exercise all endpoints. STAN fitting
is mocked to avoid running real MCMC — the integration test in
test_integration.py covers the real pipeline.
"""

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

from src.api.app import _datasets, _jobs, app
from src.api.schemas import JobStatus

SAMPLE_DATA_PATH = Path(__file__).resolve().parents[2] / "sample-data" / "churn_demo.csv"


def _make_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to CSV bytes for upload."""
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return buf.read()


def _mock_prediction_result(n_obs: int):
    """Create a mock PredictionResult with plausible values."""
    from src.models.base import PredictionResult

    rng = np.random.default_rng(0)
    means = rng.uniform(0.1, 0.9, n_obs).tolist()
    samples = rng.uniform(0.0, 1.0, (100, n_obs))

    return PredictionResult(
        posterior_mean=means,
        posterior_median=means,
        ci_50_lower=[max(0.0, m - 0.1) for m in means],
        ci_50_upper=[min(1.0, m + 0.1) for m in means],
        ci_80_lower=[max(0.0, m - 0.2) for m in means],
        ci_80_upper=[min(1.0, m + 0.2) for m in means],
        ci_95_lower=[max(0.0, m - 0.3) for m in means],
        ci_95_upper=[min(1.0, m + 0.3) for m in means],
        posterior_samples=samples,
        high_uncertainty_flags=[False] * n_obs,
        boundary_straddle_flags=[False] * n_obs,
    )


def _mock_diagnostics_summary():
    """Create a mock DiagnosticsSummary."""
    from src.inference.diagnostics import DiagnosticsSummary

    return DiagnosticsSummary(
        rhat={"alpha": 1.001, "rho[0]": 1.002, "rho[1]": 1.001},
        ess_bulk={"alpha": 800.0, "rho[0]": 750.0, "rho[1]": 780.0},
        ess_tail={"alpha": 600.0, "rho[0]": 550.0, "rho[1]": 600.0},
        n_divergences=0,
        warnings=[],
    )


def _mock_feature_relevance(feature_names: list[str]):
    """Create a mock FeatureRelevance."""
    from src.inference.feature_relevance import FeatureRelevance, LengthScaleStats

    features = []
    for i, name in enumerate(feature_names):
        features.append(
            LengthScaleStats(
                feature_index=i,
                feature_name=name,
                mean=1.5 + i * 0.5,
                median=1.4 + i * 0.5,
                ci_95_lower=0.8 + i * 0.3,
                ci_95_upper=2.5 + i * 0.7,
                samples=[1.5] * 10,
            )
        )
    return FeatureRelevance(features=features)


@pytest.fixture
def valid_csv_bytes() -> bytes:
    """Create valid CSV bytes with binary target and numeric features."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "feature_a": rng.standard_normal(50),
        "feature_b": rng.standard_normal(50),
        "target": rng.choice([0, 1], size=50),
    })
    return _make_csv_bytes(df)


@pytest.fixture
def non_csv_bytes() -> bytes:
    """Create bytes that are clearly not a valid CSV."""
    return b"\x89PNG\r\n\x1a\n fake image data"


@pytest.fixture(autouse=True)
def _clear_state():
    """Clear in-memory stores before each test."""
    _datasets.clear()
    _jobs.clear()
    yield
    _datasets.clear()
    _jobs.clear()


@pytest.fixture
def client():
    """Create an httpx AsyncClient for the FastAPI app."""
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


class TestUpload:
    """Tests for the upload endpoint."""

    async def test_upload_valid_csv(self, client: AsyncClient, valid_csv_bytes: bytes):
        """POST a valid CSV file and get column analysis back."""
        response = await client.post(
            "/api/upload",
            files={"file": ("test.csv", valid_csv_bytes, "text/csv")},
            data={"target_column": "target"},
        )
        assert response.status_code == 200
        body = response.json()
        assert "dataset_id" in body
        assert "feature_a" in body["columns"]["kept_columns"]
        assert "feature_b" in body["columns"]["kept_columns"]
        assert body["stats"]["n_rows"] == 50
        assert body["stats"]["n_features"] == 2

    async def test_upload_invalid_file(self, client: AsyncClient, non_csv_bytes: bytes):
        """Uploading a non-CSV file returns 400."""
        response = await client.post(
            "/api/upload",
            files={"file": ("image.png", non_csv_bytes, "image/png")},
            data={"target_column": "target"},
        )
        assert response.status_code == 400

    async def test_upload_missing_target(self, client: AsyncClient, valid_csv_bytes: bytes):
        """Uploading without specifying a valid target column returns 400."""
        response = await client.post(
            "/api/upload",
            files={"file": ("test.csv", valid_csv_bytes, "text/csv")},
            data={"target_column": "nonexistent"},
        )
        assert response.status_code == 400

    async def test_upload_no_file(self, client: AsyncClient):
        """Uploading without a file returns 422."""
        response = await client.post(
            "/api/upload",
            data={"target_column": "target"},
        )
        assert response.status_code == 422


class TestFitModel:
    """Tests for the model fitting endpoints."""

    async def _upload_dataset(self, client: AsyncClient, csv_bytes: bytes) -> str:
        """Helper: upload a dataset and return its dataset_id."""
        response = await client.post(
            "/api/upload",
            files={"file": ("test.csv", csv_bytes, "text/csv")},
            data={"target_column": "target"},
        )
        return response.json()["dataset_id"]

    async def test_fit_model_returns_job_id(
        self, client: AsyncClient, valid_csv_bytes: bytes
    ):
        """POST fit config returns a job ID with pending/running status."""
        dataset_id = await self._upload_dataset(client, valid_csv_bytes)

        with patch("src.api.routes.model._run_fitting_job"):
            response = await client.post(
                "/api/fit",
                json={
                    "dataset_id": dataset_id,
                    "target_column": "target",
                    "method": "auto",
                    "comparison_mode": False,
                    "train_split": 0.8,
                },
            )
        assert response.status_code == 202
        body = response.json()
        assert "job_id" in body
        assert body["status"] in ("pending", "running")

    async def test_fit_invalid_dataset_id(self, client: AsyncClient):
        """Fitting with a nonexistent dataset ID returns 404."""
        with patch("src.api.routes.model._run_fitting_job"):
            response = await client.post(
                "/api/fit",
                json={
                    "dataset_id": "nonexistent",
                    "target_column": "target",
                },
            )
        assert response.status_code == 404

    async def test_fit_status_pending(
        self, client: AsyncClient, valid_csv_bytes: bytes
    ):
        """Immediately after fit, status is pending or running."""
        dataset_id = await self._upload_dataset(client, valid_csv_bytes)

        with patch("src.api.routes.model._run_fitting_job"):
            fit_resp = await client.post(
                "/api/fit",
                json={
                    "dataset_id": dataset_id,
                    "target_column": "target",
                },
            )
        job_id = fit_resp.json()["job_id"]

        status_resp = await client.get(f"/api/fit/{job_id}/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["status"] in ("pending", "running")

    async def test_fit_status_nonexistent_job(self, client: AsyncClient):
        """Checking status of a nonexistent job returns 404."""
        response = await client.get("/api/fit/nonexistent/status")
        assert response.status_code == 404


class TestResults:
    """Tests for the results endpoints."""

    async def _setup_completed_job(
        self, client: AsyncClient, valid_csv_bytes: bytes
    ) -> str:
        """Helper: upload dataset, create job, and manually mark it completed with mock results."""
        # Upload dataset
        upload_resp = await client.post(
            "/api/upload",
            files={"file": ("test.csv", valid_csv_bytes, "text/csv")},
            data={"target_column": "target"},
        )
        dataset_id = upload_resp.json()["dataset_id"]

        # Create job (with mocked background task)
        with patch("src.api.routes.model._run_fitting_job"):
            fit_resp = await client.post(
                "/api/fit",
                json={
                    "dataset_id": dataset_id,
                    "target_column": "target",
                    "method": "hsgp",
                },
            )
        job_id = fit_resp.json()["job_id"]

        # Manually populate job results (simulating completed fitting)
        n_train = 40
        n_test = 10
        feature_names = ["feature_a", "feature_b"]

        _jobs[job_id]["status"] = JobStatus.completed
        _jobs[job_id]["method_used"] = "hsgp"
        _jobs[job_id]["train_predictions"] = _mock_prediction_result(n_train)
        _jobs[job_id]["test_predictions"] = _mock_prediction_result(n_test)
        _jobs[job_id]["diagnostics"] = _mock_diagnostics_summary()
        _jobs[job_id]["feature_relevance"] = _mock_feature_relevance(feature_names)
        _jobs[job_id]["fit_time_seconds"] = 5.2
        _jobs[job_id]["n_chains"] = 4
        _jobs[job_id]["n_samples_per_chain"] = 1000
        _jobs[job_id]["feature_names"] = feature_names
        _jobs[job_id]["train_indices"] = list(range(n_train))
        _jobs[job_id]["test_indices"] = list(range(n_train, n_train + n_test))
        _jobs[job_id]["y_train"] = [0] * 20 + [1] * 20
        _jobs[job_id]["y_test"] = [0] * 5 + [1] * 5

        return job_id

    async def test_results_not_ready(
        self, client: AsyncClient, valid_csv_bytes: bytes
    ):
        """Before fitting completes, predictions returns 409 (not ready)."""
        upload_resp = await client.post(
            "/api/upload",
            files={"file": ("test.csv", valid_csv_bytes, "text/csv")},
            data={"target_column": "target"},
        )
        dataset_id = upload_resp.json()["dataset_id"]

        with patch("src.api.routes.model._run_fitting_job"):
            fit_resp = await client.post(
                "/api/fit",
                json={
                    "dataset_id": dataset_id,
                    "target_column": "target",
                },
            )
        job_id = fit_resp.json()["job_id"]

        # Job is still pending/running
        response = await client.get(f"/api/results/{job_id}/predictions")
        assert response.status_code == 409

    async def test_predictions_completed(
        self, client: AsyncClient, valid_csv_bytes: bytes
    ):
        """After fitting, predictions returns valid data."""
        job_id = await self._setup_completed_job(client, valid_csv_bytes)

        response = await client.get(f"/api/results/{job_id}/predictions")
        assert response.status_code == 200
        body = response.json()
        assert body["job_id"] == job_id
        assert body["method"] == "hsgp"
        assert len(body["train_predictions"]) == 40
        assert len(body["test_predictions"]) == 10
        # Check prediction structure
        pred = body["train_predictions"][0]
        assert "posterior_mean" in pred
        assert "ci_95_lower" in pred
        assert "high_uncertainty" in pred

    async def test_diagnostics_completed(
        self, client: AsyncClient, valid_csv_bytes: bytes
    ):
        """After fitting, diagnostics returns MCMC health info."""
        job_id = await self._setup_completed_job(client, valid_csv_bytes)

        response = await client.get(f"/api/results/{job_id}/diagnostics")
        assert response.status_code == 200
        body = response.json()
        assert body["n_divergences"] == 0
        assert "alpha" in body["rhat"]
        assert body["fit_time_seconds"] > 0

    async def test_feature_relevance_completed(
        self, client: AsyncClient, valid_csv_bytes: bytes
    ):
        """After fitting, feature relevance returns length-scale posteriors."""
        job_id = await self._setup_completed_job(client, valid_csv_bytes)

        response = await client.get(f"/api/results/{job_id}/feature-relevance")
        assert response.status_code == 200
        body = response.json()
        assert len(body["features"]) == 2
        feat = body["features"][0]
        assert "feature_name" in feat
        assert "mean" in feat
        assert "rank" in feat

    async def test_results_nonexistent_job(self, client: AsyncClient):
        """Fetching results for a nonexistent job returns 404."""
        response = await client.get("/api/results/nonexistent/predictions")
        assert response.status_code == 404

    async def test_posterior_samples_train_obs(
        self, client: AsyncClient, valid_csv_bytes: bytes
    ):
        """Posterior samples for a train observation returns correct data."""
        job_id = await self._setup_completed_job(client, valid_csv_bytes)

        # obs_index 0 is in train_indices (0..39)
        response = await client.get(f"/api/results/{job_id}/posterior-samples/0")
        assert response.status_code == 200
        body = response.json()
        assert body["job_id"] == job_id
        assert body["obs_index"] == 0
        assert body["split"] == "train"
        assert body["n_samples"] == 100  # mock uses 100 samples
        assert len(body["samples"]) == 100
        assert all(isinstance(s, float) for s in body["samples"])

    async def test_posterior_samples_test_obs(
        self, client: AsyncClient, valid_csv_bytes: bytes
    ):
        """Posterior samples for a test observation returns correct data."""
        job_id = await self._setup_completed_job(client, valid_csv_bytes)

        # obs_index 40 is in test_indices (40..49)
        response = await client.get(f"/api/results/{job_id}/posterior-samples/40")
        assert response.status_code == 200
        body = response.json()
        assert body["obs_index"] == 40
        assert body["split"] == "test"
        assert body["n_samples"] == 100

    async def test_posterior_samples_not_found_obs(
        self, client: AsyncClient, valid_csv_bytes: bytes
    ):
        """Posterior samples for a nonexistent observation returns 404."""
        job_id = await self._setup_completed_job(client, valid_csv_bytes)

        # obs_index 999 is neither in train (0..39) nor test (40..49)
        response = await client.get(f"/api/results/{job_id}/posterior-samples/999")
        assert response.status_code == 404

    async def test_posterior_samples_not_ready(
        self, client: AsyncClient, valid_csv_bytes: bytes
    ):
        """Posterior samples before fitting completes returns 409."""
        upload_resp = await client.post(
            "/api/upload",
            files={"file": ("test.csv", valid_csv_bytes, "text/csv")},
            data={"target_column": "target"},
        )
        dataset_id = upload_resp.json()["dataset_id"]

        with patch("src.api.routes.model._run_fitting_job"):
            fit_resp = await client.post(
                "/api/fit",
                json={
                    "dataset_id": dataset_id,
                    "target_column": "target",
                },
            )
        job_id = fit_resp.json()["job_id"]

        response = await client.get(f"/api/results/{job_id}/posterior-samples/0")
        assert response.status_code == 409

    async def test_posterior_samples_nonexistent_job(self, client: AsyncClient):
        """Posterior samples for a nonexistent job returns 404."""
        response = await client.get("/api/results/nonexistent/posterior-samples/0")
        assert response.status_code == 404


class TestDemo:
    """Tests for the demo endpoint."""

    async def test_demo_load(self, client: AsyncClient):
        """GET /api/demo/load returns churn dataset info."""
        response = await client.get("/api/demo/load")
        assert response.status_code == 200
        body = response.json()
        assert "dataset_id" in body
        assert body["stats"]["n_rows"] == 800
        assert body["columns"]["target_column"] == "churned"
        assert "tenure_months" in body["columns"]["kept_columns"]


class TestExport:
    """Tests for the export endpoints."""

    async def _setup_completed_job(
        self, client: AsyncClient, valid_csv_bytes: bytes
    ) -> str:
        """Same helper as TestResults — upload, create job, populate with mock data."""
        upload_resp = await client.post(
            "/api/upload",
            files={"file": ("test.csv", valid_csv_bytes, "text/csv")},
            data={"target_column": "target"},
        )
        dataset_id = upload_resp.json()["dataset_id"]

        with patch("src.api.routes.model._run_fitting_job"):
            fit_resp = await client.post(
                "/api/fit",
                json={
                    "dataset_id": dataset_id,
                    "target_column": "target",
                    "method": "hsgp",
                },
            )
        job_id = fit_resp.json()["job_id"]

        n_train = 40
        n_test = 10
        feature_names = ["feature_a", "feature_b"]

        _jobs[job_id]["status"] = JobStatus.completed
        _jobs[job_id]["method_used"] = "hsgp"
        _jobs[job_id]["train_predictions"] = _mock_prediction_result(n_train)
        _jobs[job_id]["test_predictions"] = _mock_prediction_result(n_test)
        _jobs[job_id]["diagnostics"] = _mock_diagnostics_summary()
        _jobs[job_id]["feature_relevance"] = _mock_feature_relevance(feature_names)
        _jobs[job_id]["fit_time_seconds"] = 5.2
        _jobs[job_id]["n_chains"] = 4
        _jobs[job_id]["n_samples_per_chain"] = 1000
        _jobs[job_id]["feature_names"] = feature_names
        _jobs[job_id]["train_indices"] = list(range(n_train))
        _jobs[job_id]["test_indices"] = list(range(n_train, n_train + n_test))
        _jobs[job_id]["y_train"] = [0] * 20 + [1] * 20
        _jobs[job_id]["y_test"] = [0] * 5 + [1] * 5

        return job_id

    async def test_export_csv(
        self, client: AsyncClient, valid_csv_bytes: bytes
    ):
        """After fitting, export returns valid CSV content."""
        job_id = await self._setup_completed_job(client, valid_csv_bytes)

        response = await client.get(f"/api/export/{job_id}/csv")
        assert response.status_code == 200
        body = response.json()
        assert body["content_type"] == "text/csv"
        assert body["filename"].endswith(".csv")
        # Verify CSV content has header and data rows
        lines = body["content"].strip().split("\n")
        assert len(lines) > 1  # header + at least one data row
        assert "posterior_mean" in lines[0]

    async def test_export_markdown(
        self, client: AsyncClient, valid_csv_bytes: bytes
    ):
        """After fitting, export markdown returns a summary."""
        job_id = await self._setup_completed_job(client, valid_csv_bytes)

        response = await client.get(f"/api/export/{job_id}/markdown")
        assert response.status_code == 200
        body = response.json()
        assert body["content_type"] == "text/markdown"
        assert "# Model Summary" in body["content"]

    async def test_export_not_ready(
        self, client: AsyncClient, valid_csv_bytes: bytes
    ):
        """Export before fitting completes returns 409."""
        upload_resp = await client.post(
            "/api/upload",
            files={"file": ("test.csv", valid_csv_bytes, "text/csv")},
            data={"target_column": "target"},
        )
        dataset_id = upload_resp.json()["dataset_id"]

        with patch("src.api.routes.model._run_fitting_job"):
            fit_resp = await client.post(
                "/api/fit",
                json={
                    "dataset_id": dataset_id,
                    "target_column": "target",
                },
            )
        job_id = fit_resp.json()["job_id"]

        response = await client.get(f"/api/export/{job_id}/csv")
        assert response.status_code == 409
