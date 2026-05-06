"""
Friction-map utilities for the race project.

A deterministic mu(x, y) field is built into this module, so students do not
need any external data file beyond the track CSV. The field is centered on
Berlin 2018 and includes a low-mu patch so the solver reaction to variable
friction is visible.

Workflow:
    weights, n_q, sigma = fit_weights(track)
    # inside amigo component:
    mu_k = mu_eval(n, weights[k], n_q, sigma, am.exp)

with

    mu_k(n) = sum_q  weights[k, q] * exp( -(n - n_q[q])^2 / (2 sigma^2) )
"""

import numpy as np


# ---------------------------------------------------------------------------
# Built-in mu(x, y) field
# ---------------------------------------------------------------------------
# Baseline mu plus a Gaussian low-mu patch. Adjust these constants to change
# the difficulty of the variable-mu problem.
MU_BASELINE = 1.00
MU_PATCH_DEPTH = 0.20        # mu reduction at the patch center
MU_PATCH_CENTER = (250.0, 50.0)   # (x, y) in track coordinates [m]
MU_PATCH_RADIUS = 60.0       # 1-sigma radius of the patch [m]


def mu_field(x, y):
    """Analytic mu(x, y) used by fit_weights.

    Returns MU_BASELINE minus a Gaussian dip centred on MU_PATCH_CENTER.
    """
    dx = np.asarray(x) - MU_PATCH_CENTER[0]
    dy = np.asarray(y) - MU_PATCH_CENTER[1]
    return MU_BASELINE - MU_PATCH_DEPTH * np.exp(
        -(dx * dx + dy * dy) / (2.0 * MU_PATCH_RADIUS ** 2)
    )


# ---------------------------------------------------------------------------
# Gaussian basis
# ---------------------------------------------------------------------------
def default_basis(n_gauss=5, n_max=5.0):
    """5 Gaussians uniformly spanning [-n_max, n_max], sigma = center spacing."""
    n_q = np.linspace(-n_max, n_max, n_gauss)
    sigma = float(n_q[1] - n_q[0])
    return n_q, sigma


# ---------------------------------------------------------------------------
# Per-node least-squares fit
# ---------------------------------------------------------------------------
def fit_weights(track, n_q=None, sigma=None, n_samples=31, reg=1e-4):
    """Fit per-node Gaussian-basis weights to the built-in mu(x, y) field.

    For each node k, samples mu along the lateral line spanning the track at
    that node, then solves a small Tikhonov-regularised least-squares problem.

    Returns (weights, n_q, sigma) with weights.shape = (num_nodes, n_gauss).
    """
    if n_q is None or sigma is None:
        n_q, sigma = default_basis()
    n_gauss = len(n_q)
    two_sigma_sq = 2.0 * sigma * sigma

    # centerline tangent angle
    psi = np.arctan2(np.gradient(track.y), np.gradient(track.x))
    sin_psi, cos_psi = np.sin(psi), np.cos(psi)

    # lateral samples per node, covering [-w_right_k, +w_left_k]
    t = np.linspace(0.0, 1.0, n_samples)
    n_samp = (-track.w_right[:, None]
              + (track.w_left + track.w_right)[:, None] * t[None, :])

    # world-frame positions along the lateral line at each node
    xq = track.x[:, None] - n_samp * sin_psi[:, None]
    yq = track.y[:, None] + n_samp * cos_psi[:, None]

    # evaluate the built-in mu field (analytic, so no data file needed)
    mu_samp = mu_field(xq, yq)

    # batched per-node LS: (Phi^T Phi + reg I) w_k = Phi^T mu_k
    diff = n_samp[:, :, None] - n_q
    Phi = np.exp(-(diff * diff) / two_sigma_sq)
    PhiT = np.transpose(Phi, (0, 2, 1))
    weights = np.linalg.solve(
        PhiT @ Phi + reg * np.eye(n_gauss),
        PhiT @ mu_samp[:, :, None],
    ).squeeze(-1)
    return weights, n_q, sigma


# ---------------------------------------------------------------------------
# Symbolic evaluator (use inside amigo component.compute)
# ---------------------------------------------------------------------------
def mu_eval(n, weights, n_q, sigma, exp_fn):
    """mu(n) = sum_q weights[q] * exp(-(n - n_q[q])^2 / (2 sigma^2)).

    Pass `am.exp` for amigo symbolic use, `np.exp` for numerical debugging.
    """
    two_sigma_sq = 2.0 * sigma * sigma
    out = 0.0
    for q in range(len(n_q)):
        d = n - n_q[q]
        out = out + weights[q] * exp_fn(-(d * d) / two_sigma_sq)
    return out
