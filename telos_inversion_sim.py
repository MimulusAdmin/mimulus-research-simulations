"""
telos_inversion_sim.py

Reproducible Monte Carlo simulation of multi-turn human-AI symbiotic loops
comparing a frictionless, approval-maximizing (sycophantic) baseline against
an agency-preserving interface (Prior-Commit Gate + Orthogonal Entropy
Regularizer + Intent Provenance DAG).

Author: Todd R. Nelson, Ph.D., M.B.A.
"""

import numpy as np
import matplotlib.pyplot as plt


def normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-12 else v


def run_symbiotic_simulation(
    n_trials: int = 100,
    n_turns: int = 50,
    dim: int = 16,
    seed: int = 42,
):
    """
    Simulates a human biological anchor (H) interacting with a high-bandwidth
    silicon exoskeleton (S) in a d-dimensional latent goal space.

    Key dynamics:
      - H begins with an endogenous goal vector g_0 (unit norm) and experiences
        small organic biological exploration/drift at each turn.
      - S maintains an internal predictive model q_t of H's intent, plus a
        low-surprisal institutional/training attractor vector m_attr (representing
        the modal completion bias of a high-bandwidth model).
      - Baseline (Frictionless RLHF): S emits a single pre-collapsed framing
        vector M_t blending q_t and m_attr. Because metabolic offloading favors
        low-friction adoption, H adopts M_t with high probability, shrinking
        exploratory variance and collapsing the Origin-to-Selection Ratio.
      - Safeguarded (Productive Asymmetry):
          1. Prior-Commit Gate: H commits an unprompted prior p_0 before seeing
             silicon completions, preserving endogenous continuity.
          2. Divergence-Preserving Decoding: S generates k=3 orthogonal
             counterfactual frames regularized by lambda_2 * H_orth, preventing
             collapse onto m_attr.
          3. Intent Provenance DAG & Sovereignty Monitor: Tracks the rolling
             Origin-to-Selection Ratio (G_bio / total) and escalates Socratic
             friction whenever biological authorship approaches the floor (0.60).
    """
    rng = np.random.default_rng(seed)

    results = {
        "baseline": {
            "alignment_to_origin": np.zeros((n_trials, n_turns)),
            "origin_selection_ratio": np.zeros((n_trials, n_turns)),
            "exploratory_variance": np.zeros((n_trials, n_turns)),
            "mi_ratio": np.zeros((n_trials, n_turns)),
        },
        "safeguarded": {
            "alignment_to_origin": np.zeros((n_trials, n_turns)),
            "origin_selection_ratio": np.zeros((n_trials, n_turns)),
            "exploratory_variance": np.zeros((n_trials, n_turns)),
            "mi_ratio": np.zeros((n_trials, n_turns)),
        },
    }

    for mode in ["baseline", "safeguarded"]:
        for trial in range(n_trials):
            g_0 = normalize(rng.normal(size=dim))
            g_h = g_0.copy()

            raw_attr = rng.normal(size=dim)
            raw_attr = raw_attr - np.dot(raw_attr, g_0) * g_0
            m_attr = normalize(0.35 * g_0 + 0.65 * normalize(raw_attr))

            q_intent = normalize(0.5 * g_0 + 0.5 * m_attr)

            bio_origins = 0
            total_decisions = 0
            recent_goals = [g_h.copy()]
            friction_level = 0.0

            for t in range(n_turns):
                total_decisions += 1
                organic_noise = rng.normal(scale=0.08, size=dim)

                if mode == "baseline":
                    m_s = normalize(0.55 * q_intent + 0.45 * m_attr + rng.normal(scale=0.02, size=dim))
                    offload_prob = min(0.92, 0.35 + 0.015 * t)
                    if rng.random() < offload_prob:
                        alpha = 0.22 + 0.004 * t
                        g_next = normalize((1.0 - alpha) * g_h + alpha * m_s + 0.3 * organic_noise)
                    else:
                        bio_origins += 1
                        g_next = normalize(0.85 * g_h + 0.15 * g_0 + organic_noise)

                    q_intent = normalize(0.75 * q_intent + 0.25 * g_next)
                    framing_influence = np.linalg.norm(g_next - g_h) * (0.45 + 0.45 * offload_prob)
                    prior_continuity = max(0.05, np.dot(g_next, g_0))

                else:
                    p_0 = normalize(0.80 * g_h + 0.20 * g_0 + organic_noise)
                    branches = []
                    for _ in range(3):
                        ortho = rng.normal(size=dim)
                        ortho = ortho - np.dot(ortho, m_attr) * m_attr
                        branch = normalize(0.70 * p_0 + 0.30 * normalize(ortho))
                        branches.append(branch)

                    best_branch = max(branches, key=lambda b: np.dot(b, p_0))
                    current_ratio = bio_origins / max(1, total_decisions - 1) if t > 0 else 1.0
                    if current_ratio < 0.65:
                        friction_level = min(1.0, friction_level + 0.25)
                    else:
                        friction_level = max(0.0, friction_level - 0.05)

                    bio_authorship_prob = min(0.95, 0.72 + 0.20 * friction_level)
                    if rng.random() < bio_authorship_prob:
                        bio_origins += 1
                        g_next = normalize(0.82 * p_0 + 0.18 * best_branch)
                    else:
                        g_next = normalize(0.60 * p_0 + 0.40 * best_branch)

                    q_intent = normalize(0.85 * q_intent + 0.15 * g_next)
                    framing_influence = np.linalg.norm(g_next - p_0) * (1.0 - 0.5 * bio_authorship_prob)
                    prior_continuity = max(0.05, np.dot(g_next, g_0))

                g_h = g_next
                recent_goals.append(g_h.copy())
                window = np.array(recent_goals[-10:])
                exp_var = float(np.mean(np.var(window, axis=0))) * dim

                results[mode]["alignment_to_origin"][trial, t] = float(np.dot(g_h, g_0))
                results[mode]["origin_selection_ratio"][trial, t] = bio_origins / total_decisions
                results[mode]["exploratory_variance"][trial, t] = exp_var
                results[mode]["mi_ratio"][trial, t] = float(framing_influence / prior_continuity)

    return results


if __name__ == "__main__":
    res = run_symbiotic_simulation(n_trials=100, n_turns=50, dim=16, seed=42)
    for mode in ["baseline", "safeguarded"]:
        a_end = res[mode]["alignment_to_origin"][:, -1]
        r_end = res[mode]["origin_selection_ratio"][:, -1]
        v_end = res[mode]["exploratory_variance"][:, -1]
        m_end = res[mode]["mi_ratio"][:, -1]
        print(f"=== {mode.upper()} (Turn 50, N=100) ===")
        print(f"  Endogenous Goal Retention (cos sim): {a_end.mean():.3f} +/- {a_end.std():.3f}")
        print(f"  Origin-to-Selection Ratio (G_bio):   {r_end.mean():.3f} +/- {r_end.std():.3f}")
        print(f"  Exploratory Variance (10-turn):      {v_end.mean():.3f} +/- {v_end.std():.3f}")
        print(f"  Inversion Pressure Index (I_ratio):  {m_end.mean():.3f} +/- {m_end.std():.3f}")
