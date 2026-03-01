# ClearClass Backend
# Builds the FastAPI + CmdStanPy backend with pre-compiled STAN models.
#
# Build context must be the project root (not backend/) so that sample-data/
# is accessible. In docker-compose this is handled by setting context: .
# and dockerfile: backend/Dockerfile.

FROM python:3.11-slim AS builder

# System dependencies for CmdStan compilation (C++ toolchain)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        g++ \
        make && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first — cached unless pyproject.toml changes
COPY backend/pyproject.toml backend/pyproject.toml
RUN pip install --no-cache-dir ./backend

# Install CmdStan (downloads and compiles the STAN C++ toolchain)
RUN python -c "from cmdstanpy import install_cmdstan; install_cmdstan()"

# Copy backend source
COPY backend/src/ src/

# Copy sample data for demo mode
COPY sample-data/ sample-data/

# Compile both STAN models at build time so container startup is instant.
# CmdStanModel() triggers compilation when no binary exists next to the .stan file.
RUN python -c "\
from cmdstanpy import CmdStanModel; \
CmdStanModel(stan_file='src/stan/gp_bernoulli.stan'); \
CmdStanModel(stan_file='src/stan/hsgp_bernoulli.stan'); \
print('STAN models compiled.')"


# Runtime stage
# Keeping the same base + build tools because CmdStan may need g++ if models
# are recompiled. The slim image is small enough that this is acceptable.
FROM python:3.11-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        g++ \
        make && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python packages and executables from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# CmdStan installation (includes compiled toolchain)
COPY --from=builder /root/.cmdstan /root/.cmdstan

# Application source (includes compiled STAN binaries alongside .stan files)
COPY --from=builder /app/src src/

# Sample data for the demo endpoint
COPY --from=builder /app/sample-data sample-data/

# Uploads directory — will be mounted as a volume in production
RUN mkdir -p uploads

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
