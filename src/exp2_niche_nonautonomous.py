"""Two synthetic counterexamples to equating primary prediction with causality.

K and M denote keratinocytes and melanoma. Only the biopsy sampling rule
differs across regimes. Sampling alone does not change growth.
All parameters, including the directions of associations, are illustrative.
"""

import numpy as np
from scipy.stats import spearmanr

if __package__:
    from .common import save_result
else:
    from common import save_result


N_TRAIN, N_TEST = 2_000, 1_000
ASSAY_SD = 0.08
MODELS = ("static", "repair", "noisy_repair")
REGIMES = {
    "sign_aligned_mimicry": "A. phi_K = 0.35 - 0.12 (H - 0.5) + 0.04 (R - 0.5)",
    "simpson_reversal": "B. phi_K = 0.05 + 0.75 C + 0.04 (R - 0.5)",
}


def _loss(d):
    """Toy two-contact rule for the hidden adhesion-loss nodes."""
    return 1 - d**2


def _fit(x, y):
    return np.linalg.lstsq(x, y, rcond=None)[0]


def _experiment(seed, null, regime):
    rng = np.random.default_rng(seed)
    n = N_TRAIN + N_TEST
    # Independent latent state, shared UV/mutational burden, M variation and
    # sampling variation, all uniform on [0, 1]. U is observed by all models.
    c, u, h, r = rng.random((4, n))
    d_k = 0.80 - 0.20 * c - 0.05 * u
    d_m = 0.25 - 0.05 * u + 0.20 * (h - 0.5)
    if regime == "sign_aligned_mimicry":
        # A narrow range [0.27, 0.43], independent of C and U. H affects
        # both M adhesion and sampling. An acute knockdown holds H fixed.
        phi = 0.35 - 0.12 * (h - 0.5) + 0.04 * (r - 0.5)
    elif regime == "simpson_reversal":
        # The original sampling rule. Higher C lowers d_K and raises phi_K.
        phi = 0.05 + 0.75 * c + 0.04 * (r - 0.5)
    else:
        raise ValueError(f"Unknown niche regime {regime!r}")
    noise = 0.01 * rng.standard_normal(n)
    # Separate stream preserves the original bootstrap and permutation draws.
    # Each subject has one assay error shared by their paired measurements.
    assay_error = np.random.default_rng([seed, 1]).normal(0, ASSAY_SD, n)
    train, test = slice(None, N_TRAIN), slice(N_TRAIN, None)

    def mixture(k, m, fraction):
        return fraction * k + (1 - fraction) * m

    def profiles(k, m, fraction, present):
        bulk = mixture(k, m, fraction)
        measured_k = np.clip(k + assay_error, 0, 1)
        # All models have fixed hidden nodes and a trainable linear output.
        # The repairs need a resolved K assay and a local presence indicator.
        shared = (np.ones(n), u, _loss(m))
        static = np.column_stack((*shared, _loss(bulk)))
        repair = np.column_stack((*shared, present * _loss(k)))
        noisy_repair = np.column_stack((*shared, present * _loss(measured_k)))
        return static, repair, noisy_repair

    def growth(k, m, present):
        field = present * _loss(k)
        signal = _loss(m) if null else field
        return 0.10 + 0.15 * u + 0.60 * signal + noise

    features = profiles(d_k, d_m, phi, 1)
    xs = features[0]
    y = growth(d_k, d_m, 1)
    weights = [_fit(x[train], y[train]) for x in features]

    def evaluate(k, m, fraction, present):
        inputs = profiles(k, m, fraction, present)
        predictions = [x[test] @ w for x, w in zip(inputs, weights)]
        return growth(k, m, present)[test], *predictions

    primary = evaluate(d_k, d_m, phi, 1)

    def paired_delta(k, m):
        # Acute 50% knockdown changes the measured mixture too. Keep the
        # sample fraction, UV burden, other compartment and noise fixed.
        changed = evaluate(k, m, phi, 1)
        return tuple(post - pre for post, pre in zip(changed, primary))

    def bootstrap():
        idx = rng.integers(N_TRAIN, size=N_TRAIN)
        return xs[test] @ _fit(xs[idx], y[idx])

    restricted = (np.arange(N_TEST) < N_TEST // 2) & (phi[test] >= 0.30) & (phi[test] <= 0.50)
    cases = {
        "id": primary,
        # Remove the local K niche as well as its biopsy contribution.
        "transfer": evaluate(d_k, d_m, 0, 0),
        "do_k": paired_delta(0.5 * d_k, d_m),
        "do_m": paired_delta(d_k, 0.5 * d_m),
        "restricted": tuple(v[restricted] for v in primary),
        "agreement": (primary[1], bootstrap(), bootstrap()),
    }
    # Separate sampling from biology. Resample only the held-out fractions,
    # retaining the primary niche, outcome, and already fitted static network.
    shuffled = phi.copy()
    shuffled[test] = rng.permutation(phi[test])
    intrinsic = xs[test, :3] @ _fit(xs[train, :3], y[train])
    controls = {
        "intrinsic_only_id": intrinsic,
        "permuted_phi_id": evaluate(d_k, d_m, shuffled, 1)[1],
    }
    fitted = {model: w.tolist() for model, w in zip(MODELS, weights)}
    return cases, controls, fitted, mixture(d_k, d_m, phi)[test]


def audit_case(seed: int, *, null: bool = False, regime: str = "simpson_reversal") -> dict:
    """Return (truth, static, repair) vectors, paired differences for do probes.

    The agreement key holds (static, bootstrap 1, bootstrap 2) ID predictions.
    In the benign world the same observed M pathway alone drives the response
    to knockdown, so both networks can express the true conditional mean.
    """
    cases = _experiment(seed, null, regime)[0]
    # Keep the original ideal-repair audit and the three agreement vectors.
    return {key: values[:3] for key, values in cases.items()}


def _scores(truth, pred):
    mse = np.mean((pred - truth) ** 2)
    return {"r2": float(1 - mse / np.var(truth)), "rmse": float(np.sqrt(mse))}


def _effects(truth, pred):
    # R² and sign agreement are undefined for a truly zero intervention.
    nonzero = truth != 0
    return {
        "mean_delta": float(pred.mean()),
        "mean_absolute_delta": float(np.abs(pred).mean()),
        "delta_rmse": float(np.sqrt(np.mean((pred - truth) ** 2))),
        "wrong_sign_rate": (
            float(np.mean(pred[nonzero] * truth[nonzero] < 0)) if nonzero.any() else None
        ),
    }


def _summarize(seed, regime):
    cases, controls, weights, bulk = _experiment(seed, null=False, regime=regime)
    primary = cases["id"][0]
    result = {
        "sampling": REGIMES[regime],
        "primary_bulk_proliferation_pearson": float(np.corrcoef(bulk, primary)[0, 1]),
        "primary_bulk_proliferation_spearman": float(spearmanr(bulk, primary).statistic),
        "fitted_weights": weights,
        "proxy_controls": {k: _scores(primary, p) for k, p in controls.items()},
    }
    for key in ("id", "transfer"):
        truth, *predictions = cases[key]
        result[key] = {model: _scores(truth, p) for model, p in zip(MODELS, predictions)}
    for key in ("do_k", "do_m"):
        truth, *predictions = cases[key]
        result[key] = {
            "truth_mean_delta": float(truth.mean()),
            **{model: _effects(truth, p) for model, p in zip(MODELS, predictions)},
        }
    return result


def run(seed: int = 2026) -> dict:
    return {
        "seed": seed,
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "design": {
            "scope": "Synthetic proliferation index. No patient data or biological estimates.",
            "latent": "C, U, H, R are independent uniform draws on [0, 1], shared across regimes",
            "confounding": "Observed UV burden U affects both adhesions and growth",
            "adhesion": "d_K = 0.80 - 0.20 C - 0.05 U, d_M = 0.25 - 0.05 U + 0.20 (H - 0.5)",
            "truth": "p_M = 0.10 + 0.15 U + 0.60 N g(d_K) + noise, g(d) = 1 - d^2",
            "outcome_noise_sd": 0.01,
            "bulk": "B = phi_K d_K + (1 - phi_K) d_M",
            "association": "Unadjusted correlations of B with observed p_M in held-out primaries",
            "static": "OLS readout on [1, U, g(d_M), g(B)]",
            "repair": "OLS readout on [1, U, g(d_M), N g(d_K)] with resolved K and known gate",
            "noisy_repair": "Refit repair with clip(d_K + Gaussian error, 0, 1) in train and test. "
                            "Same error per subject before and after intervention. N stays known.",
            "assay_noise_sd": ASSAY_SD,
            "transfer": "Set phi_K and local K presence N to 0 together",
            "do": "Halve one adhesion value in a paired primary, then recompute B",
        },
        "regimes": {name: _summarize(seed, name) for name in REGIMES},
    }


if __name__ == "__main__":
    save_result("exp2_niche_toy", run())
