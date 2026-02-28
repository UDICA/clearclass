// Hilbert Space Approximate Gaussian Process Binary Classifier with ARD
//
// Bernoulli likelihood with logit link, squared exponential (RBF) kernel,
// and Automatic Relevance Determination — one length-scale per feature.
//
// Uses the Hilbert space basis function approximation from Riutort-Mayol
// et al. (2023) to avoid the O(N^3) cost of the full GP covariance matrix.
// The key idea: approximate the GP kernel via a truncated series of
// eigenfunctions of the Laplacian on a bounded domain, converting the GP
// into a weighted sum of basis functions with only M*D parameters.
//
// Multi-dimensional strategy: ADDITIVE decomposition (sum of 1D HSGPs).
// A product kernel would require M^D basis functions (exponential in D).
// The additive approach uses M*D basis functions (linear in D) and still
// captures independent non-linear effects per feature. The trade-off is
// that cross-feature interactions are not modeled — this is acceptable
// for many practical problems and is the standard approach for HSGP with
// ARD in moderate dimensions.

functions {
  // Spectral density of the squared exponential kernel at frequency omega.
  // This is the Fourier transform of the SE kernel:
  //   S(omega) = alpha^2 * sqrt(2*pi) * rho * exp(-0.5 * rho^2 * omega^2)
  //
  // For the 1D case, this tells us how much variance the kernel allocates
  // to each frequency component. High-frequency components (large omega)
  // get exponentially less weight, controlled by the length-scale rho.
  real spd_se(real alpha, real rho, real omega) {
    return square(alpha) * sqrt(2 * pi()) * rho * exp(-0.5 * square(rho * omega));
  }

  // Eigenvalues of the negative Laplacian on [-L, L] with Dirichlet
  // boundary conditions: lambda_m = (m * pi / (2 * L))^2
  // These are the squared frequencies of the Fourier basis functions
  // on the bounded domain.
  vector eigenvalues_laplacian(int M, real L) {
    vector[M] lambda;
    for (m in 1:M) {
      lambda[m] = square(m * pi() / (2 * L));
    }
    return lambda;
  }

  // Basis functions of the Laplacian eigenproblem on [-L, L]:
  //   phi_m(x) = 1/sqrt(L) * sin(m * pi * (x + L) / (2 * L))
  //
  // These form an orthonormal basis on [-L, L]. Each one captures
  // oscillations at a specific frequency. The GP approximation works
  // by weighting these basis functions according to the spectral density
  // of the kernel at their corresponding eigenvalue.
  matrix basis_functions(int N, int M, real L, vector x) {
    matrix[N, M] phi;
    for (m in 1:M) {
      phi[, m] = sin(m * pi() * (x + L) / (2 * L)) / sqrt(L);
    }
    return phi;
  }
}

data {
  int<lower=1> N;                  // number of training observations
  int<lower=1> D;                  // number of features
  matrix[N, D] X;                  // training feature matrix (standardized)
  array[N] int<lower=0, upper=1> y; // binary response
  int<lower=0> N_test;             // number of test observations (0 if none)
  matrix[N_test, D] X_test;       // test feature matrix (standardized)
  int<lower=1> M;                  // basis functions per dimension

  // Boundary factor: L_d = L_factor * max(|X[:,d]|).
  // Controls how far beyond the observed data the domain extends.
  // 1.5 is a common default — extending 50% past the data range prevents
  // boundary artifacts where the basis functions are forced to zero.
  // Too small: edge effects corrupt predictions near data boundaries.
  // Too large: wastes basis functions on empty regions.
  real<lower=1> L_factor;
}

transformed data {
  // Domain boundaries and eigenvalues for each dimension.
  // The HSGP approximation is defined on a bounded interval [-L_d, L_d]
  // per dimension. L_d must be large enough to contain all training AND
  // test data, with some margin (controlled by L_factor).
  vector[D] L;
  array[D] matrix[N, M] PHI_train;      // basis functions evaluated at training points
  array[D] matrix[N_test, M] PHI_test;  // basis functions evaluated at test points
  matrix[D, M] LAMBDA;                  // eigenvalues per dimension

  for (d in 1:D) {
    // Domain boundary: extend beyond the observed data range.
    // We consider both train and test data to ensure the domain covers
    // all points we'll need predictions for.
    real max_abs_train = max(abs(X[, d]));
    real max_abs;
    if (N_test > 0) {
      real max_abs_test = max(abs(X_test[, d]));
      max_abs = fmax(max_abs_train, max_abs_test);
    } else {
      max_abs = max_abs_train;
    }
    // Guard against constant features (max_abs = 0 after standardization)
    L[d] = L_factor * fmax(max_abs, 0.1);

    // Eigenvalues of the Laplacian for this dimension
    LAMBDA[d] = eigenvalues_laplacian(M, L[d])';

    // Evaluate basis functions at training and test locations
    PHI_train[d] = basis_functions(N, M, L[d], X[, d]);
    if (N_test > 0) {
      PHI_test[d] = basis_functions(N_test, M, L[d], X_test[, d]);
    }
  }
}

parameters {
  // Signal variance: same interpretation as the full GP.
  // Controls the overall scale of the latent function.
  // Half-normal(0,2) is weakly informative — allows strong signals
  // while regularizing against extreme function values on the logit scale.
  real<lower=0> alpha;

  // Per-feature ARD length-scales: shorter = feature more relevant.
  // Inv-gamma(3,1) prevents collapse to zero (overfitting) and has
  // a heavy right tail for naturally shrinking irrelevant features.
  vector<lower=0>[D] rho;

  // Basis function weights: one set of M weights per dimension.
  // These are the "raw" weights — they get scaled by sqrt(spectral_density)
  // in the transformed parameters block. With the standard normal prior on
  // beta, the effective prior on the weighted basis functions matches the
  // GP prior (up to the truncation approximation).
  matrix[D, M] beta;
}

transformed parameters {
  // Latent GP function values at training locations, computed as the sum
  // of D independent 1D HSGP approximations.
  vector[N] f = rep_vector(0.0, N);

  // For each dimension, the HSGP contribution is:
  //   f_d(x) = sum_{m=1}^{M} beta_{d,m} * sqrt(S_d(lambda_{d,m})) * phi_{d,m}(x_d)
  //
  // where S_d is the spectral density of the SE kernel with parameters
  // (alpha/sqrt(D), rho_d). We divide alpha by sqrt(D) so that the total
  // signal variance across all dimensions stays at alpha^2 — without this,
  // adding dimensions would inflate the function magnitude.
  for (d in 1:D) {
    vector[M] spd_sqrt;
    for (m in 1:M) {
      // Spectral density at this eigenvalue, with per-dimension signal
      // variance alpha/sqrt(D) to maintain the total variance budget.
      real s = spd_se(alpha / sqrt(D), rho[d], sqrt(LAMBDA[d, m]));
      spd_sqrt[m] = sqrt(s);
    }
    // f_d contribution: PHI_train[d] is N x M, (spd_sqrt .* beta[d]') is M x 1
    f += PHI_train[d] * (spd_sqrt .* beta[d]');
  }
}

model {
  // --- Priors ---

  // Signal variance: half-normal(0, 2).
  // Same rationale as the full GP: on the logit scale, this allows the
  // latent function to push probabilities comfortably into [0.02, 0.98].
  alpha ~ normal(0, 2);

  // ARD length-scales: inv_gamma(3, 1) per dimension.
  // Prevents collapse to zero while allowing short length-scales for
  // informative features. Same prior as the full GP for comparability.
  rho ~ inv_gamma(3, 1);

  // Basis function weights: standard normal.
  // This is the "non-centered" analog for the HSGP — the beta values are
  // i.i.d. N(0,1), then scaled by sqrt(spectral_density) in the transformed
  // parameters block. This gives the correct GP-implied prior on f.
  to_vector(beta) ~ std_normal();

  // --- Likelihood ---
  // Bernoulli with logit link: P(y=1 | f) = inv_logit(f)
  y ~ bernoulli_logit(f);
}

generated quantities {
  // Posterior predictive probabilities for training observations.
  vector[N] p_train = inv_logit(f);

  // Posterior predictive probabilities for test observations.
  // The HSGP basis functions are pre-computed in transformed data,
  // so evaluating at test points is just a matrix-vector product
  // with the same weights — no need for the conditional GP formula.
  vector[N_test] p_test;
  vector[N_test] f_test;

  if (N_test > 0) {
    f_test = rep_vector(0.0, N_test);
    for (d in 1:D) {
      vector[M] spd_sqrt;
      for (m in 1:M) {
        real s = spd_se(alpha / sqrt(D), rho[d], sqrt(LAMBDA[d, m]));
        spd_sqrt[m] = sqrt(s);
      }
      f_test += PHI_test[d] * (spd_sqrt .* beta[d]');
    }
    p_test = inv_logit(f_test);
  }
}
