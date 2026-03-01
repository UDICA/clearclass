# Methodology

This document covers the statistical approach behind ClearClass: why Gaussian Processes, how the model is specified, how inference works, and how the HSGP approximation scales it to larger datasets.

## Why Gaussian Processes?

The goal is per-observation uncertainty quantification for binary classification. Several approaches can produce uncertainty estimates — Bayesian neural networks, MC dropout, ensemble methods, conformal prediction — but Gaussian Processes are the most principled choice for this problem:

1. **The uncertainty is exact (given the model).** GP posterior uncertainty comes directly from Bayesian inference. There is no approximation to the posterior (for the full GP), no calibration step, and no ad-hoc interpretation of ensemble disagreement. The uncertainty is a first-class output of the model, not an afterthought.

2. **The uncertainty is observation-specific.** Each input gets its own posterior distribution, with width determined by the local density of training data. A GP naturally produces wider intervals in data-sparse regions and narrower intervals where data is abundant. This is the property that makes the uncertainty actionable for decisions.

3. **Automatic feature relevance.** With an ARD kernel, the model learns per-feature length-scales during inference. This gives principled feature importance with full posterior uncertainty — no permutation testing, no SHAP approximations, and no separate feature selection step.

4. **Interpretable kernel structure.** The squared exponential kernel has a clear interpretation: it encodes the assumption that the latent function is smooth and that nearby points in feature space should have similar predictions. The length-scales directly encode "how nearby is nearby" for each feature.

The trade-off is computational cost: full GP classification scales as O(N^3) due to the covariance matrix decomposition. ClearClass addresses this with the HSGP approximation for larger datasets.

## Model Specification

### Likelihood

Bernoulli with logit link:

```
P(y_i = 1 | f_i) = logit^{-1}(f_i)
```

where `f_i` is the latent GP function value at observation `x_i`. The logit link maps the unconstrained GP output to [0, 1].

### Kernel

Squared exponential (RBF) with Automatic Relevance Determination:

```
k(x_i, x_j) = alpha^2 * exp(-0.5 * sum_d ((x_{i,d} - x_{j,d}) / rho_d)^2)
```

- `alpha` (signal variance): controls the overall magnitude of the latent function. On the logit scale, this determines how far predictions can push toward 0 or 1.
- `rho_d` (length-scale for feature d): controls how rapidly the function varies along dimension d. Shorter length-scale means the feature has more influence on the prediction.

The kernel is implemented by rescaling each feature column by `1/rho_d` and then computing the isotropic SE kernel with signal variance `alpha^2`. This is algebraically equivalent to the ARD kernel but more efficient in STAN.

### Priors

**Length-scales** (`rho`): `inv_gamma(3, 1)` independently per dimension.

- Mode at 0.5 on standardized features.
- Finite mean (0.5) and variance. The shape parameter of 3 ensures both moments exist.
- Prevents collapse toward zero, which would cause overfitting (the function wiggles wildly, memorizing noise).
- Heavy right tail allows long length-scales for genuinely irrelevant features, effectively shrinking them out of the model.
- This is a standard default for GP length-scales on standardized inputs.

**Signal variance** (`alpha`): `half_normal(0, 2)`.

- Weakly informative. Allows the latent function to reach values of ~4 on the logit scale, corresponding to probabilities of ~0.02 or ~0.98.
- The half-normal shape gently regularizes against extreme function values while imposing minimal information.

**Jitter**: `1e-6` added to the covariance matrix diagonal.

- Ensures numerical stability of the Cholesky decomposition.
- Small enough to not distort the posterior, large enough to prevent failures from near-duplicate training points after standardization.

### Parameterization

Non-centered parameterization for the latent GP values:

```
f_raw ~ N(0, I)
f = L_K * f_raw
```

where `L_K` is the Cholesky factor of the covariance matrix `K`.

In centered form (`f ~ multi_normal(0, K)`), the posterior develops strong correlations between `f` and the kernel hyperparameters, creating a funnel geometry that the NUTS sampler struggles with. The non-centered form decouples the raw values from the hyperparameters, giving the sampler a much easier target geometry.

## Inference

ClearClass uses the NUTS (No-U-Turn Sampler) via STAN for posterior inference.

### Why STAN

- Mature, extensively tested implementation of Hamiltonian Monte Carlo.
- Built-in diagnostics: divergences, tree depth, energy Bayesian fraction of missing information.
- Cholesky decomposition for numerical stability with covariance matrices.
- Efficient gradient computation via automatic differentiation.
- The `.stan` model files are self-contained, readable, and reproducible.

### Sampling Configuration

Default: 4 chains, 1,000 warmup iterations, 1,000 post-warmup draws per chain (4,000 total posterior samples). These defaults produce reliable posteriors for most datasets in the target size range. All values are configurable via environment variables.

### Posterior Predictive Distribution

For each observation, ClearClass extracts the full posterior predictive distribution P(y=1 | x):

- **Training observations**: The posterior predictive probability is `inv_logit(f_i)` at each MCMC iteration, where `f_i` is the latent function value sampled in that iteration.
- **Test observations**: The GP conditional distribution `f_test | f_train` is computed using the cross-covariance between test and training points, solved via the Cholesky factor. A sample from this conditional is drawn at each MCMC iteration, giving a proper posterior predictive sample that captures both epistemic uncertainty (across MCMC iterations) and conditional uncertainty (within each iteration).

From the posterior samples, ClearClass computes: posterior mean, median, 50%/80%/95% credible intervals, and uncertainty flags for observations with wide intervals or intervals straddling the decision boundary.

## HSGP Approximation

For datasets with N >= 1,000 observations, the O(N^3) cost of the full GP covariance matrix becomes prohibitive. ClearClass uses the Hilbert Space approximate Gaussian Process (HSGP) from [Riutort-Mayol et al. (2023)](https://doi.org/10.1007/s11222-022-10167-2).

### Core Idea

The SE kernel can be represented as an infinite series in the eigenfunctions of the Laplacian operator on a bounded domain [-L, L]. Truncating this series at M terms gives a finite-rank approximation to the kernel. The GP then becomes a weighted sum of M basis functions, with computational cost that scales as O(N * M) instead of O(N^3).

The basis functions are:

```
phi_m(x) = (1 / sqrt(L)) * sin(m * pi * (x + L) / (2 * L))
```

and the corresponding eigenvalues are:

```
lambda_m = (m * pi / (2 * L))^2
```

The weight for each basis function is determined by the spectral density of the SE kernel evaluated at the eigenvalue frequency:

```
S(omega) = alpha^2 * sqrt(2*pi) * rho * exp(-0.5 * rho^2 * omega^2)
```

### Additive Decomposition

A product kernel in D dimensions would require M^D basis functions (exponential in D). ClearClass uses an additive decomposition: the latent function is the sum of D independent 1D HSGPs, one per feature:

```
f(x) = sum_{d=1}^{D} f_d(x_d)
```

This requires only M * D basis functions (linear in D). The trade-off is that cross-feature interactions are not modeled — the latent function captures independent non-linear effects per feature. For most practical binary classification problems, this is an excellent trade-off between expressiveness and computational feasibility.

The signal variance is divided by `sqrt(D)` per dimension so that the total variance budget remains `alpha^2` regardless of the number of features.

### Boundary Factor

The domain boundary `L_d` for each dimension is set to `L_factor * max(|X[:, d]|)`, where `L_factor = 1.5` by default. This extends the approximation domain 50% beyond the observed data range, preventing boundary artifacts where the basis functions are forced to zero near the edges of the data.

### When HSGP Works Well

- Smooth latent functions (which the SE kernel assumes).
- Sufficient basis functions to capture the relevant frequency content. The default of 20 per dimension is adequate for most problems with standardized features.
- Data that does not crowd the domain boundaries.

### When HSGP May Struggle

- Very short length-scales relative to the domain size (high-frequency content requires more basis functions).
- Strong cross-feature interactions (the additive decomposition cannot capture these).
- Extremely high-dimensional problems (though the additive decomposition mitigates this).

### Comparison Mode

For datasets under 1,000 observations, ClearClass can fit both the full GP and HSGP on the same data and compare them. The comparison reports:

- RMSE of posterior means between the two methods.
- Mean 95% credible interval overlap (proportion of the union that overlaps).
- Mean absolute difference in posterior means.
- Per-observation comparison showing where the two methods agree and disagree.

This allows users to verify the HSGP approximation quality on a dataset similar to their target before committing to HSGP on a larger dataset where the full GP is infeasible.

## Feature Relevance via ARD

The ARD kernel learns one length-scale `rho_d` per feature. The relationship between length-scale and feature relevance is direct:

- **Short length-scale**: The function varies rapidly along this dimension. Small changes in the feature value lead to different predictions. The feature is informative.
- **Long length-scale**: The function is nearly flat along this dimension. The feature has little influence on predictions.

ClearClass ranks features by their posterior median length-scale (ascending — shortest first, most relevant first) and displays the full posterior distribution of each length-scale as a ridge plot.

### Why This is Better Than Permutation Importance

Permutation importance gives you a single number per feature with no measure of how uncertain that number is. ARD length-scales give you a full posterior distribution — you can see not just that Feature A is more relevant than Feature B, but *how confident the model is* in that ranking. Two features with overlapping length-scale posteriors are effectively tied; two with well-separated posteriors are clearly different in importance.

## Diagnostics

ClearClass monitors three key MCMC diagnostics and flags warnings when thresholds are exceeded:

### Rhat (Potential Scale Reduction Factor)

Measures whether the MCMC chains have converged to the same distribution. Values close to 1.0 indicate convergence.

- **Threshold**: Rhat > 1.01 triggers a warning.
- **What it means**: If Rhat is high, the chains have not mixed — the posterior estimates are unreliable. Common causes: insufficient warmup, poorly identified model, or difficult posterior geometry.

### Effective Sample Size (ESS)

Estimates how many independent samples the MCMC chains represent, accounting for autocorrelation. Higher is better.

- **Threshold**: ESS (bulk or tail) < 400 triggers a warning.
- **What it means**: Low ESS means the posterior estimates are noisy. The posterior mean may be reliable, but tail quantities (credible intervals) may not be. Running more iterations helps.

### Divergent Transitions

Indicate regions where the NUTS sampler's numerical integrator broke down, suggesting the posterior geometry is problematic.

- **Threshold**: Any divergence triggers a warning.
- **What it means**: Divergences signal that some region of the posterior is not being explored correctly. The results may be biased. Common causes: sharp curvatures in the posterior (often fixed by reparameterization) or a model that is too flexible for the data.

All three diagnostics are computed per parameter and aggregated into a summary. The worst-case values are reported, and any parameter-specific warnings are listed.
