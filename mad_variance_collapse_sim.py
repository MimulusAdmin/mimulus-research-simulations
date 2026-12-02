"""
mad_variance_collapse_sim.py

Reproducible Monte Carlo simulation of Model Autophagy Disorder (MAD) across
recursive generative training generations, comparing:
  1. Unanchored recursive training (Delete-by-Default).
  2. Algorithmic self-verification anchored to degrading P_j (Reference Drift).
  3. Permanent P_0 ground-truth anchoring (Permanent Cognitive Memory Layer).

Author: Todd R. Nelson, Ph.D., M.B.A. and Justin Page
"""

import numpy as np


def run_mad_simulation(n_trials: int = 100, n_gens: int = 25, n_samples: int = 2000, seed: int = 42):
    """
    Models recursive estimation of a 1D heavy-tailed mixture distribution P_0
    (representing human ground truth with tail edge cases) across n_gens.
    """
    rng = np.random.default_rng(seed)

    def sample_p0(size):
        is_tail = rng.random(size) < 0.12
        core = rng.normal(0.0, 1.0, size)
        signs = rng.choice([-1.0, 1.0], size)
        tails = rng.normal(signs * 3.5, 0.6, size)
        return np.where(is_tail, tails, core)

    ref_p0 = sample_p0(50000)
    var_p0 = float(np.var(ref_p0))

    modes = ["unanchored", "self_verified_pj", "anchored_p0"]
    var_ratio = {m: np.zeros((n_trials, n_gens + 1)) for m in modes}
    tail_mass = {m: np.zeros((n_trials, n_gens + 1)) for m in modes}

    for mode in modes:
        for trial in range(n_trials):
            samples = sample_p0(n_samples)
            var_ratio[mode][trial, 0] = float(np.var(samples)) / var_p0
            tail_mass[mode][trial, 0] = float(np.mean(np.abs(samples) > 2.5))

            for g in range(1, n_gens + 1):
                mu_hat = float(np.mean(samples))
                sd_hat = max(0.05, float(np.std(samples)))

                if mode == "unanchored":
                    samples = rng.normal(mu_hat, sd_hat * 0.92, n_samples)

                elif mode == "self_verified_pj":
                    cand = rng.normal(mu_hat, sd_hat * 0.95, int(n_samples * 1.25))
                    z_scores = np.abs((cand - mu_hat) / max(sd_hat, 1e-6))
                    keep_idx = np.argsort(z_scores)[:n_samples]
                    samples = cand[keep_idx]

                elif mode == "anchored_p0":
                    n_real = int(n_samples * 0.25)
                    n_syn = n_samples - n_real
                    real_part = sample_p0(n_real)
                    syn_part = rng.normal(mu_hat, sd_hat * 0.94, n_syn)
                    samples = np.concatenate([real_part, syn_part])

                var_ratio[mode][trial, g] = float(np.var(samples)) / var_p0
                tail_mass[mode][trial, g] = float(np.mean(np.abs(samples) > 2.5))

    return var_ratio, tail_mass, var_p0


if __name__ == "__main__":
    vr, tm, vp0 = run_mad_simulation(n_trials=100, n_gens=25, n_samples=2000, seed=42)
    print(f"Reference P_0 Variance: {vp0:.3f}")
    for m in ["unanchored", "self_verified_pj", "anchored_p0"]:
        v25 = vr[m][:, -1]
        t25 = tm[m][:, -1] * 100.0
        print(f"=== {m.upper()} (Gen 25, N=100) ===")
        print(f"  Variance Retention (sigma^2 / sigma_0^2): {v25.mean():.3f} +/- {v25.std():.3f}")
        print(f"  Tail Mass (|x| > 2.5):                    {t25.mean():.2f}% +/- {t25.std():.2f}%")
