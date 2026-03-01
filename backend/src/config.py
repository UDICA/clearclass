"""Application configuration via environment variables.

Uses pydantic-settings to load configuration from environment variables
prefixed with CLEARCLASS_. Defaults are tuned for local development —
production values should be set via env vars or a .env file.
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """ClearClass application settings.

    All settings can be overridden via environment variables prefixed
    with ``CLEARCLASS_`` (e.g., ``CLEARCLASS_PORT=9000``).

    Attributes:
        host: Bind address for the API server.
        port: Port for the API server.
        cors_origins: Allowed CORS origins for the frontend.
        upload_dir: Directory for temporary uploaded files.
        max_upload_size_mb: Maximum upload file size in megabytes.
        mcmc_chains: Number of MCMC chains for STAN sampling.
        mcmc_warmup: Number of warmup iterations per chain.
        mcmc_samples: Number of post-warmup draws per chain.
        mcmc_threads_per_chain: Threads per chain (for within-chain parallelism).
        hsgp_basis_functions: Number of HSGP basis functions per dimension.
        train_split: Fraction of data used for training.
        hsgp_threshold: Observation count above which HSGP is used by default.
    """

    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:5173"]
    upload_dir: str = "./uploads"
    max_upload_size_mb: int = 50
    mcmc_chains: int = 4
    mcmc_warmup: int = 1000
    mcmc_samples: int = 1000
    mcmc_threads_per_chain: int = 1
    hsgp_basis_functions: int = 20
    train_split: float = 0.8
    hsgp_threshold: int = 1000

    model_config = {"env_prefix": "CLEARCLASS_"}


settings = Settings()
