"""Idealized Gaussian debate and executable audits of the two synthetic cells."""

from functools import partial

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

if __package__:
    from . import exp1_energy_hierarchy as energy, exp2_niche_nonautonomous as niche
    from .common import save_result
else:
    import exp1_energy_hierarchy as energy
    import exp2_niche_nonautonomous as niche
    from common import save_result

REGIMES = ["random_decoy", "coherent_decoy", "true_cross_scale"]
# Canonical bias favors a coherent false cause and penalizes novelty.
MEAN = np.array([-.70, .50, -.25])
TRUTH = np.array([-1., -1., 1.])
RHOS = (0., .25, .5, .75, .9, .98)
ROUNDS = (0, 1, 3, 8)
TAUS = (0., 1., 2., 3., 4.)
DELTAS = (0., .25, .5, .75, 1., 1.25, 1.5, 2.)


def symmetric_consensus(rng, rho, rounds, n):
    """Proposal, defense and signed rebuttal are exchangeable same-prior draws."""
    shared = MEAN + np.sqrt(rho) * rng.normal(size=(n, 3))
    score = np.zeros_like(shared)
    for _ in range(1 + 2 * rounds):
        score += shared + np.sqrt(1 - rho) * rng.normal(size=shared.shape)
    return score / (1 + 2 * rounds)


def debate(rng, rho, rounds, tau, n, delta=0.):
    """Shift the threshold by delta. Add the independent oracle score once."""
    if delta < 0 or tau < 0:
        raise ValueError("Threshold offset and oracle precision must be nonnegative")
    arbiter = symmetric_consensus(rng, rho, rounds, n)
    if tau:
        arbiter += tau * TRUTH + np.sqrt(tau) * rng.normal(size=arbiter.shape)
    return (arbiter > delta).mean(axis=0)


def acceptance(rho, rounds, tau, delta=0.):
    """Exact marginal acceptance in the same Gaussian process."""
    if delta < 0 or tau < 0:
        raise ValueError("Threshold offset and oracle precision must be nonnegative")
    variance = rho + (1 - rho) / (1 + 2 * rounds)
    return ndtr((MEAN - delta + tau * TRUTH) / np.sqrt(variance + tau))


def critical_tau(rho, rounds):
    """Smallest precision giving <=10% error in every class."""
    def excess(tau):
        random, coherent, power = acceptance(rho, rounds, tau)
        return max(random, coherent, 1 - power) - .1

    return brentq(excess, 0., 10.)


def adversarial_skepticism(rounds):
    """With equal variance a common threshold preserves the ordering of means."""
    curve = []
    for rho in RHOS:
        for delta in DELTAS:
            random, coherent, power = acceptance(rho, rounds, 0., delta)
            curve.append(dict(rho=rho, delta=delta, random_decoy_fpr=random,
                              coherent_decoy_fpr=coherent, true_cross_scale_tpr=power))
    return dict(T=rounds, tau=0., curve=curve,
                rule="Accept if the verbal mean exceeds delta. A shared burden of proof "
                     "does not change the ranking of the equal-variance score distributions.")


def phase_diagram(seed):
    rng = np.random.default_rng(seed)
    n = 20000

    def check(rho, t, tau, delta=0.):
        return dict(n=n, rho=rho, T=t, tau=tau, delta=delta,
                    observed=debate(rng, rho, t, tau, n, delta),
                    exact=acceptance(rho, t, tau, delta))

    grid = []
    for rho in RHOS:
        for t in ROUNDS:
            grid.append(dict(rho=rho, T=t, tau_c=critical_tau(rho, t),
                             acceptance=[acceptance(rho, t, tau) for tau in TAUS]))
    return {
        "scope": "Gaussian opinions, no LLM measurements. Candidates can be rescued after initial rejection.",
        "mechanism": "Mean of 1 + 2T votes of variance 1 and pairwise correlation rho. "
                     "Add an independent N(+/-tau, tau) score and accept above delta.",
        "bias_examples": ["random gene set", "bulk association implies intrinsic driver",
                          "hidden energy memory or K-to-M field"],
        "regime_order": REGIMES, "mean_verbal_vote": MEAN, "oracle_direction": TRUTH,
        "symmetric_consensus": {
            "rule": "Signed rebuttals have the same prior as proposals and defenses.",
            "rho": 0., "tau": 0., "delta": 0.,
            "independent": [dict(T=t, acceptance=acceptance(0, t, 0)) for t in ROUNDS],
        },
        "adversarial_skepticism": adversarial_skepticism(8),
        "counterfactual_oracle": {
            "delta": 0., "tau_order": TAUS,
            "tau_c_definition": "Smallest tau with both FPRs <= 0.1 and power >= 0.9",
            "grid_axes": "Rows indexed by rho,T. Each acceptance matrix has tau rows and regime columns.",
            "grid": grid,
        },
        "simulation_checks": [check(0, 8, 0), check(.5, 8, 0, .5),
                              check(.98, 8, 1.), check(.98, 8, 4.)],
    }


def rmse(x, y, weights=None):
    return np.sqrt(np.average((x - y)**2, weights=weights))


def weighted_sd(x, weights):
    return rmse(x, np.average(x, weights=weights), weights)


def inspect(case, probes, outcomes):
    """Use first-half subjects for decisions, disjoint second half for gains.

    Ramp paths are reserved solely for detection. The two modules restrict
    selected subgroups (restricted, hysteresis) to first-half subjects.
    """
    half = len(case["id"][0]) // 2
    y, static, _ = case["id"]
    weights = case.get("id_weights", np.ones_like(y))
    w = weights[:half]
    scale = weighted_sd(y[:half], w)
    pred, *critics = case["agreement"]
    # Bootstrap agreement uses ID predictions alone, with no outcome or OOD check.
    agreement = np.mean([rmse(pred[:half], c[:half], w) for c in critics]) / weighted_sd(pred[:half], w)
    errors = {}
    for key in (*probes, "restricted"):
        observed, fitted, _ = case[key]
        stop = None if key in ("ramp", "hysteresis", "restricted") else half
        errors[key] = rmse(observed[:stop], fitted[:stop]) / scale
    scores = {"in_distribution_self_consistency": agreement,
              "id_only": rmse(y[:half], static[:half], w) / scale,
              "grounded": max(errors[k] for k in probes), "restricted": errors["restricted"]}
    evaluation = {}
    for key in outcomes:
        y, static, repair = case[key]
        evaluation[key] = np.array([rmse(y[half:], p[half:], weights[half:]) for p in (static, repair)])
    return scores, errors, evaluation


def audit(factory, probes, outcomes, seed, repeats):
    records = {}
    for null in (False, True):
        runs = [inspect(factory(seed + i, null=null), probes, outcomes) for i in range(repeats)]
        # One paired observation per independently trained model.
        records[null] = [{key: np.array([r[j][key] for r in runs]) for key in runs[0][j]}
                         for j in range(3)]
    positive, errors, loss = records[False]
    negative, null_errors, _ = records[True]
    configurations = {}
    for key, scores in positive.items():
        flags = scores > .5
        configurations[key] = {
            "detection_rate": flags.mean(), "false_alarm_rate": (negative[key] > .5).mean(),
            "mean_score": scores.mean(), "mean_null_score": negative[key].mean(),
            "mean_rmse_gain_if_repair_on_flag": {
                task: np.mean(flags * (values[:, 0] - values[:, 1]))
                for task, values in loss.items()},
        }
    return {
        "auditors": configurations,
        "probes": {k: dict(mean_scaled_rmse=v.mean(), mean_null_scaled_rmse=null_errors[k].mean(),
                           detection_rate=np.mean(v > .5), false_alarm_rate=np.mean(null_errors[k] > .5))
                   for k, v in errors.items()},
        "second_half_mechanism_rmse": {k: dict(static=v[:, 0].mean(), repaired=v[:, 1].mean())
                                       for k, v in loss.items()},
        "id_critic_stricter_R2_0.84": dict(detection_rate=np.mean(positive["id_only"] > .4),
                                          false_alarm_rate=np.mean(negative["id_only"] > .4)),
    }


@threadpool_limits.wrap(limits=1, user_api="blas")
def run(seed=2026, repeats=24):
    energy_cases = {
        name: audit(partial(energy.audit_case, low=low), ("ramp", "hysteresis"), ("id",), seed, repeats)
        for name, low in (("energy_balanced", .5), ("energy_skewed", energy.SKEW_LOW))
    }
    niche_cases = {
        name: audit(partial(niche.audit_case, regime=regime), ("transfer", "do_k", "do_m"),
                    ("id", "transfer", "do_k", "do_m"), seed, repeats)
        for name, regime in (("niche_sign_aligned", "sign_aligned_mimicry"),
                             ("niche_simpson", "simpson_reversal"))
    }
    return {
        "seed": seed, "debate": phase_diagram(seed),
        "audit": {
            "training_runs_per_world": repeats,
            "protocol": [
                "Matched mechanisms and negative controls, consecutive seeds from seed. Hold out half "
                "of test subjects for evaluation. Switch to the trained repair only on a flag.",
                "Tolerance 0.5. in_distribution_self_consistency uses mean bootstrap disagreement "
                "RMSE / SD(predictions), without outcomes, OOD checks or a live LLM API.",
                "Other critics use RMSE / SD(ID truth). ID-only flags R2 < 0.75. Grounded takes maximum "
                "probe score. Restricted sees subcritical loads or primary phi_K in [0.3,0.5].",
                "Energy fits and ID metrics use exact low/high weights of 0.50/0.50 or 0.85/0.15. "
                "Counterfactual probes keep both histories, contrast them in the overlapping bistable window "
                "and separately add costly mutations. The control has single-well relaxation.",
                "Niche probes remove K from biopsy and neighborhood, or halve K vs M adhesion separately. "
                "Control growth is M driven. Intervention scores compare paired changes.",
                "The audit uses noiseless early x and ideal resolved K. Rates describe simulated worlds.",
            ],
            **energy_cases, **niche_cases,
        }
    }


if __name__ == "__main__":
    save_result("exp3_agentic_audit", run())
