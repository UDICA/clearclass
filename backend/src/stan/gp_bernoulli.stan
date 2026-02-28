// Full Gaussian Process Binary Classifier with ARD
//
// Bernoulli likelihood with logit link, squared exponential (RBF) kernel,
// and Automatic Relevance Determination — one length-scale per feature.
//
// Uses non-centered parameterization for the latent GP to improve NUTS
// sampling geometry. In centered form (f ~ multi_normal), the posterior
// develops strong correlations between f and the kernel hyperparameters,
// creating a funnel geometry that NUTS struggles with. Non-centered
// (f = L * f_raw, f_raw ~ N(0,I)) decouples the raw values from the
// hyperparameters, giving the sampler a much easier target.

data {
  int<lower=1> N;                  // number of training observations
  int<lower=1> D;                  // number of features
  matrix[N, D] X;                  // training feature matrix (standardized)
  array[N] int<lower=0, upper=1> y; // binary response
  int<lower=0> N_test;             // number of test observations (0 if none)
  matrix[N_test, D] X_test;       // test feature matrix (standardized)
}

parameters {
  // Signal variance: controls the overall magnitude of the GP.
  // Half-normal(0,2) is weakly informative — allows the GP to express strong
  // signals but gently regularizes against unreasonably large function values.
  real<lower=0> alpha;

  // Per-feature length-scales (ARD). Shorter length-scale means the function
  // varies more rapidly along that dimension — i.e., the feature matters more.
  // Inv-gamma(3,1) prevents collapse toward zero (which would create
  // near-deterministic, overfitting behavior) while still allowing short
  // length-scales for genuinely informative features. The mode is at 0.5
  // and the distribution has a heavy right tail, letting irrelevant features
  // get long length-scales naturally.
  vector<lower=0>[D] rho;

  // Non-centered latent GP values. These are the "raw" i.i.d. standard
  // normal draws that get transformed into correlated GP values via the
  // Cholesky factor. This parameterization avoids the funnel geometry
  // that plagues centered GP models.
  vector[N] f_raw;
}

transformed parameters {
  // Latent GP function values at training locations
  vector[N] f;

  {
    // Build the RBF-ARD covariance matrix.
    // The ARD kernel is: k(x_i, x_j) = alpha^2 * exp(-0.5 * sum_d ((x_id - x_jd) / rho_d)^2)
    //
    // We implement this by scaling each feature column by 1/rho_d, then
    // computing the isotropic squared-exponential kernel with the signal
    // variance. This is algebraically equivalent to the ARD kernel.
    matrix[N, D] X_scaled;
    matrix[N, N] K;
    matrix[N, N] L;

    for (d in 1:D) {
      X_scaled[, d] = X[, d] / rho[d];
    }

    // Compute the squared-exponential covariance matrix on scaled inputs.
    // K[i,j] = alpha^2 * exp(-0.5 * sum_d ((x_id - x_jd)/rho_d)^2)
    for (i in 1:N) {
      K[i, i] = square(alpha) + 1e-6;  // diagonal: kernel at zero distance + jitter
      for (j in (i + 1):N) {
        real sq_dist = dot_self(X_scaled[i] - X_scaled[j]);
        K[i, j] = square(alpha) * exp(-0.5 * sq_dist);
        K[j, i] = K[i, j];
      }
    }

    // Jitter (1e-6 on diagonal) ensures numerical stability of the Cholesky
    // decomposition. Without it, near-duplicate training points (after scaling)
    // produce a numerically singular matrix. 1e-6 is small enough to not
    // distort the posterior but large enough for Cholesky to succeed.
    L = cholesky_decompose(K);

    // Non-centered transform: f = L * f_raw
    // Since f_raw ~ N(0, I), this gives f ~ N(0, K) — the GP prior.
    f = L * f_raw;
  }
}

model {
  // --- Priors ---

  // Signal variance: half-normal(0, 2).
  // On the logit scale, alpha controls how far the latent function deviates
  // from zero. alpha=2 means the GP can comfortably push probabilities to
  // ~0.02 or ~0.98, which is reasonable for most binary classification
  // problems. The half-normal keeps it positive with gentle regularization.
  alpha ~ normal(0, 2);

  // Length-scales: inv_gamma(3, 1) independently for each dimension.
  // Shape=3 gives finite mean (0.5) and variance, preventing both collapse
  // to zero (overfitting: function wiggles wildly) and explosion to infinity
  // (underfitting: feature ignored entirely, though this is less harmful).
  // This is a common default for GP length-scales on standardized features.
  rho ~ inv_gamma(3, 1);

  // Non-centered latent values: standard normal by construction
  f_raw ~ std_normal();

  // --- Likelihood ---
  // Bernoulli with logit link: P(y=1 | f) = inv_logit(f)
  y ~ bernoulli_logit(f);
}

generated quantities {
  // Posterior predictive probabilities for training observations.
  // These come directly from the latent function values sampled in
  // the current MCMC iteration.
  vector[N] p_train = inv_logit(f);

  // Posterior predictive probabilities for test observations.
  // We compute the GP conditional distribution:
  //   f_test | f ~ N(mu_test, Sigma_test)
  // where:
  //   mu_test = K_star * K_train^{-1} * f
  //   Sigma_test = K_test_test - K_star * K_train^{-1} * K_star^T
  //
  // We then draw from this conditional to get a proper posterior predictive
  // sample that captures BOTH epistemic uncertainty (variation across MCMC
  // iterations) AND the conditional uncertainty at each iteration.
  vector[N_test] p_test;
  vector[N_test] f_test;

  if (N_test > 0) {
    matrix[N, D] X_sc;
    matrix[N_test, D] X_test_sc;
    matrix[N, N] K_train;
    matrix[N, N] L_train;
    matrix[N_test, N] K_star;
    vector[N_test] f_test_mu;
    matrix[N, N_test] L_solve_Kstar_T;  // L^{-1} * K_star^T
    vector[N_test] f_test_var;

    // Rescale features identically to the training block
    for (d in 1:D) {
      X_sc[, d] = X[, d] / rho[d];
      X_test_sc[, d] = X_test[, d] / rho[d];
    }

    // Rebuild training covariance (same kernel as transformed parameters)
    for (i in 1:N) {
      K_train[i, i] = square(alpha) + 1e-6;
      for (j in (i + 1):N) {
        real sq_d = dot_self(X_sc[i] - X_sc[j]);
        K_train[i, j] = square(alpha) * exp(-0.5 * sq_d);
        K_train[j, i] = K_train[i, j];
      }
    }
    L_train = cholesky_decompose(K_train);

    // Cross-covariance between test and training points
    for (i in 1:N_test) {
      for (j in 1:N) {
        real sq_d = dot_self(X_test_sc[i] - X_sc[j]);
        K_star[i, j] = square(alpha) * exp(-0.5 * sq_d);
      }
    }

    // Conditional mean: mu_test = K_star * K_train^{-1} * f
    // Solved via: L * v1 = f, then L^T * v2 = v1, then mu = K_star * v2
    {
      vector[N] v;
      v = mdivide_left_tri_low(L_train, f);
      v = mdivide_right_tri_low(v', L_train)';
      f_test_mu = K_star * v;
    }

    // Conditional variance for each test point.
    // Sigma_test = K_** - K_star * K_train^{-1} * K_star^T
    // We only need the diagonal (per-point variance), computed as:
    //   var_i = k(x*_i, x*_i) - || L^{-1} * k_star_i ||^2
    L_solve_Kstar_T = mdivide_left_tri_low(L_train, K_star');

    for (i in 1:N_test) {
      real k_self = square(alpha);  // kernel at zero distance
      real explained = dot_self(L_solve_Kstar_T[, i]);
      f_test_var[i] = fmax(k_self - explained, 1e-8);  // floor at 1e-8 for safety
    }

    // Sample from the conditional distribution at each test point.
    // Each MCMC iteration produces one draw from the full posterior predictive.
    for (i in 1:N_test) {
      f_test[i] = normal_rng(f_test_mu[i], sqrt(f_test_var[i]));
    }

    p_test = inv_logit(f_test);
  }
}
