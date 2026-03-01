"""End-to-end integration test for the ClearClass backend.

Uploads the sample churn CSV via the API, triggers model fitting with
minimal MCMC settings, polls until complete, and verifies that
predictions, diagnostics, and exports are valid.

This test runs real MCMC sampling (~1-3 minutes) — mark with @pytest.mark.slow.
Run with: pytest tests/test_integration.py -v -m slow
"""

import time
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from src.api.app import app, _datasets, _jobs

SAMPLE_DATA_PATH = Path(__file__).resolve().parents[2] / "sample-data" / "churn_demo.csv"

# Minimal MCMC settings to keep the test fast while still exercising
# the full pipeline. 2 chains x 100 warmup x 100 samples ≈ 1-3 min.
_MINIMAL_CHAINS = 2
_MINIMAL_WARMUP = 100
_MINIMAL_SAMPLES = 100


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


@pytest.mark.slow
class TestEndToEndHSGP:
    """Full pipeline: upload → fit (HSGP) → poll → results → export."""

    async def test_full_pipeline_hsgp(self, client: AsyncClient):
        """Upload churn data, fit HSGP with minimal MCMC, verify all outputs."""
        # Override MCMC settings for speed
        from src import config
        original_chains = config.settings.mcmc_chains
        original_warmup = config.settings.mcmc_warmup
        original_samples = config.settings.mcmc_samples
        config.settings.mcmc_chains = _MINIMAL_CHAINS
        config.settings.mcmc_warmup = _MINIMAL_WARMUP
        config.settings.mcmc_samples = _MINIMAL_SAMPLES

        try:
            # Step 1: Load demo data
            demo_resp = await client.get("/api/demo/load")
            assert demo_resp.status_code == 200
            demo_data = demo_resp.json()
            dataset_id = demo_data["dataset_id"]
            assert demo_data["stats"]["n_rows"] == 800

            # Step 2: Start fitting (HSGP — faster than full GP for 800 rows)
            fit_resp = await client.post(
                "/api/fit",
                json={
                    "dataset_id": dataset_id,
                    "target_column": "churned",
                    "method": "hsgp",
                    "comparison_mode": False,
                    "train_split": 0.8,
                },
            )
            assert fit_resp.status_code == 202
            job_id = fit_resp.json()["job_id"]

            # Step 3: Poll until complete (timeout after 5 minutes)
            max_wait = 300  # seconds
            poll_interval = 3  # seconds
            elapsed = 0
            status = "pending"

            while elapsed < max_wait:
                status_resp = await client.get(f"/api/fit/{job_id}/status")
                assert status_resp.status_code == 200
                status_data = status_resp.json()
                status = status_data["status"]

                if status in ("completed", "failed"):
                    break

                time.sleep(poll_interval)
                elapsed += poll_interval

            assert status == "completed", (
                f"Job did not complete within {max_wait}s. "
                f"Last status: {status}, error: {status_data.get('error')}"
            )

            # Step 4: Verify predictions
            pred_resp = await client.get(f"/api/results/{job_id}/predictions")
            assert pred_resp.status_code == 200
            pred_data = pred_resp.json()

            assert pred_data["method"] == "hsgp"
            assert len(pred_data["train_predictions"]) > 0
            assert len(pred_data["test_predictions"]) > 0

            # Verify total count matches dataset
            n_train = len(pred_data["train_predictions"])
            n_test = len(pred_data["test_predictions"])
            assert n_train + n_test == 800

            # Verify prediction structure
            first_pred = pred_data["train_predictions"][0]
            assert 0.0 <= first_pred["posterior_mean"] <= 1.0
            assert first_pred["ci_95_lower"] <= first_pred["ci_95_upper"]
            assert first_pred["ci_50_lower"] <= first_pred["ci_50_upper"]
            assert first_pred["true_label"] in (0, 1)
            assert first_pred["split"] == "train"

            # Step 5: Verify diagnostics
            diag_resp = await client.get(f"/api/results/{job_id}/diagnostics")
            assert diag_resp.status_code == 200
            diag_data = diag_resp.json()

            assert diag_data["n_chains"] == _MINIMAL_CHAINS
            assert diag_data["n_samples_per_chain"] == _MINIMAL_SAMPLES
            assert diag_data["fit_time_seconds"] > 0
            assert "alpha" in diag_data["rhat"]
            assert isinstance(diag_data["n_divergences"], int)

            # Step 6: Verify feature relevance
            feat_resp = await client.get(f"/api/results/{job_id}/feature-relevance")
            assert feat_resp.status_code == 200
            feat_data = feat_resp.json()

            assert len(feat_data["features"]) == 6  # 6 numeric features in churn data
            feature_names = {f["feature_name"] for f in feat_data["features"]}
            assert "tenure_months" in feature_names
            assert "monthly_spend" in feature_names

            # Verify ranking: all ranks 1-6 present
            ranks = sorted(f["rank"] for f in feat_data["features"])
            assert ranks == [1, 2, 3, 4, 5, 6]

            # Step 7: Verify CSV export
            csv_resp = await client.get(f"/api/export/{job_id}/csv")
            assert csv_resp.status_code == 200
            csv_data = csv_resp.json()
            assert csv_data["content_type"] == "text/csv"

            csv_lines = csv_data["content"].strip().split("\n")
            assert len(csv_lines) == 801  # header + 800 data rows
            assert "posterior_mean" in csv_lines[0]

            # Step 8: Verify markdown export
            md_resp = await client.get(f"/api/export/{job_id}/markdown")
            assert md_resp.status_code == 200
            md_data = md_resp.json()
            assert md_data["content_type"] == "text/markdown"
            assert "# Model Summary" in md_data["content"]
            assert "hsgp" in md_data["content"]

        finally:
            # Restore original settings
            config.settings.mcmc_chains = original_chains
            config.settings.mcmc_warmup = original_warmup
            config.settings.mcmc_samples = original_samples
