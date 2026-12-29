"""A finite folding pool, six serial subsystems and a slow cubic switch."""

from dataclasses import dataclass
from math import comb, log2

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

if __package__:
    from .common import save_result
else:
    from common import save_result

E_TOT, HOUSEKEEPING, DRUG = 1., .20, .07
CAPACITY = E_TOT - HOUSEKEEPING
BASAL = np.array([.03, .03, .03, .03, .14, .14])
BURDEN = np.tile([.04, .06, .09, .15], (6, 1))
BURDEN[4:, 3] = -.11  # Losing costly clients frees chaperones.
LESION = np.array([.012, .018, .021, .025])
N_GENES = BURDEN.size
FOLD = 2 / np.sqrt(27)
MID, GAIN = .78, 4.
LOW = MID - FOLD / GAIN
HIGH = (MID + FOLD / GAIN + CAPACITY) / 2
SKEW_LOW = .85


def host(genes, energy=E_TOT, extra_load=0.):
    """At fast equilibrium each assembly gets the same fraction of its request."""
    g = genes.reshape(-1, 6, 4)
    request = BASAL + (g * BURDEN).sum(axis=2)
    request += np.asarray(extra_load).reshape(-1, 1) / len(BASAL)
    load = request.sum(axis=1).round(12)
    fraction = np.minimum(1., (energy - HOUSEKEEPING) / load)
    # Three maintenance events per assembly. A deficit compounds across
    # essential assemblies, with no hard cutoff in fitness.
    assembly = np.exp(-(g @ LESION)) * fraction[:, None] ** 3
    return load, request * fraction[:, None], assembly


def drive(load, buffer):
    return GAIN * (buffer + 2 * (load - buffer) - MID)


def attractor(h, previous, null=False):
    """Asymptotic state for dx/dt = x - x^3 + h (null dynamics h - x).

    The middle equilibrium separates the two basins. Outside the folds
    Cardano's single real solution erases history.
    """
    if null:
        return h
    a = np.arccos(np.clip(h / FOLD, -1., 1.)) / 3
    high, middle, low = [2 / np.sqrt(3) * np.cos(a - i * 2 * np.pi / 3)
                         for i in range(3)]
    d = np.sqrt(np.maximum(0., (h / 2) ** 2 - 1 / 27))
    single = np.cbrt(h / 2 + d) + np.cbrt(h / 2 - d)
    return np.where(abs(h) > FOLD, single, np.where(previous > middle, high, low))


def load_cycle():
    """Quasistatic loading and washout at fixed genotype."""
    loads = np.array([.60, .68, .69, .74, .78, .82, .83, .84, .90])
    x = 0.
    path = []
    for load in np.r_[loads, loads[::-1]]:
        x = attractor(drive(load, min(load, CAPACITY)), x)
        path.append(float(x))
    return dict(load=loads, increasing_x=path[:len(loads)], decreasing_x=path[len(loads):][::-1])


def relaxation_ramp():
    """Apply the same perturbation away from the separatrix at each fixed load."""
    loads = np.array([.74, .77, .80, .83, .835, .837, .838, .8381])
    dt, displacement, tolerance = .06, -.01, 1e-6
    h = drive(loads, np.minimum(loads, CAPACITY))
    stable = attractor(h, -1.)
    x = stable + displacement
    steps = np.zeros(len(loads), dtype=int)
    while np.any(active := (abs(x - stable) > tolerance)):
        x[active] += dt * (x - x**3 + h)[active]
        steps[active] += 1
    return dict(load=loads, upper_fold=HIGH, lower_branch_x=stable,
                initial_displacement=displacement, dt=dt, tolerance=tolerance,
                settling_steps=steps, settling_time=dt * steps,
                linear_relaxation_time=1 / (3 * stable**2 - 1),
                method="Euler return to absolute tolerance after displacing the low equilibrium. "
                       "Local e-folding time is the inverse magnitude of the linearized drift.")


@dataclass
class Trajectories:
    snapshot: np.ndarray
    load: np.ndarray
    early: np.ndarray
    final: np.ndarray

    @property
    def target(self):
        return (self.final > 0).astype(float)

    @property
    def dynamic(self):
        return np.column_stack([self.load, self.early])


def trajectories(genes, null=False):
    """Equilibrate low/high preparations, then step the load.

    Histories are adjacent rows. Fast feedback recruits up to .025 units
    per step. Slow memory is invisible to the pre-drug assembly assay.
    """
    load, _, assembly = host(genes)
    pre = np.repeat(load, 2)
    b = np.minimum(pre, CAPACITY)
    conditioning = np.tile([.60, .90], len(load))
    initial = attractor(drive(conditioning, np.minimum(conditioning, CAPACITY)), 0., null)
    x = attractor(drive(pre, b), initial, null)
    post = (pre + DRUG).round(12)
    for _ in range(3):
        b = np.minimum(b + np.clip(post - b, 0, .025), CAPACITY)
        h = drive(post, b)
        x = x + .06 * (h - x if null else h + x - x**3)
    final = attractor(h, x, null)
    return Trajectories(np.repeat(np.column_stack([genes, assembly]), 2, axis=0),
                        post, x, final)


def draw(rng, counts):
    """Uniform k-subsets, one per row."""
    return (rng.random((len(counts), N_GENES)).argsort(axis=1) <
            np.asarray(counts)[:, None]).astype(float)


def severity(seed):
    rng = np.random.default_rng(seed)
    k = np.repeat(np.arange(11), 2500)
    g = draw(rng, k)
    out = {"sample_per_k": 2500, "severity": "1 - product of six assembly activities",
           "information": "k flipped binary genes, log2 binomial(24,k) bits to specify their identities"}
    for name, energy in [("finite", E_TOT), ("unconstrained", np.inf)]:
        _, _, assembly = host(g, energy)
        loss = (1 - assembly.prod(axis=1)).round(12)
        trace = []
        for i in range(11):
            vals = loss[k == i]
            median, q99 = np.quantile(vals, [.50, .99])
            trace.append(dict(k=i, bits=log2(comb(N_GENES, i)), median=median, q99=q99,
                              q99_over_median=q99 / median if median else None,
                              fraction_over_half=np.mean(vals > .5)))
        med = np.array([t["median"] for t in trace])
        out[name] = dict(by_disruption=trace, spearman_k_severity=spearmanr(k, loss).statistic,
                         max_median_step=np.diff(med).max(),
                         steepest_step_ends_at_k=int(np.diff(med).argmax() + 1))
    # Titrate extra demand on WT while holding local lesion costs fixed.
    loads = CAPACITY + np.array([-.06, -.03, 0., .03, .06])
    wt = np.zeros((len(loads), N_GENES))
    out["load_ramp"] = {"load": loads}
    for name, energy in [("finite", E_TOT), ("unconstrained", np.inf)]:
        _, _, assembly = host(wt, energy, extra_load=loads - BASAL.sum())
        out["load_ramp"][name + "_loss"] = 1 - assembly.prod(axis=1)
    return out


def epistasis():
    g = np.zeros((4, N_GENES))
    g[2:, [3, 7, 11]] = 1
    g[[1, 3], 19] = 1
    out = {"order": ["WT", "relief", "three_hits", "three_hits_plus_relief"],
           "zero_based_hits": [3, 7, 11], "relief_gene": 19}
    for name, energy in [("finite", E_TOT), ("unconstrained", np.inf)]:
        load, _, assembly = host(g, energy)
        fitness = assembly.prod(axis=1)
        out[name] = dict(load=load, fitness=fitness, relief_effect=np.diff(fitness)[::2])
    return out


def history_weights(t, low):
    """Keep both outcomes per genotype. Mean weight one preserves regularization."""
    return np.tile([2 * low, 2 * (1 - low)], len(t.load) // 2)


def train_static(t, rows, low=.5):
    # Fixed gene-to-assembly map plus regularized logistic readout and gene skips.
    weights = history_weights(t, low)
    if not isinstance(rows, slice):
        # A resampled pair contributes its multiplicity to the same likelihood.
        rows, count = np.unique(rows, return_counts=True)
        weights[rows] *= count
    return LogisticRegression(max_iter=300, tol=1e-7).fit(
        t.snapshot[rows], t.target[rows], sample_weight=weights[rows])


# Fix the reduction order so L-BFGS follows the same trajectory in direct
# calls and in the full runner, independent of the configured BLAS pool size.
@threadpool_limits.wrap(limits=1, user_api="blas")
def train_mlp(t, seed, low):
    model = MLPClassifier(hidden_layer_sizes=(4,), activation="tanh", solver="lbfgs",
                          alpha=1., max_iter=1000, random_state=seed)
    return model.fit(t.snapshot, t.target, sample_weight=history_weights(t, low))


def train_dynamic(t, seed, low, noise=0.):
    x = np.column_stack([t.load, t.early + noise])
    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=8, random_state=seed)
    return tree.fit(x, t.target, sample_weight=history_weights(t, low))


def predict(models, t):
    static, repair = models
    return t.target, static.predict_proba(t.snapshot)[:, 1], repair.predict_proba(t.dynamic)[:, 1]


def experiment(seed, null=False, low=.5):
    """Split by genotype before generating pairs. Reserve genetic ramps for audit."""
    rng = np.random.default_rng(seed)
    order = rng.random((64, N_GENES))
    order[:, BURDEN.ravel() < 0] = 2
    rank = order.argsort(axis=1).argsort(axis=1)
    paths = (rank[:, None, :] < np.arange(2, 10)[None, :, None]).reshape(-1, N_GENES)
    g = np.unique(draw(rng, rng.integers(2, 11, 5000)), axis=0)
    codes = 1 << np.arange(N_GENES)
    g = rng.permutation(g[~np.isin(g @ codes, paths @ codes)])
    train, test = trajectories(g[:3000], null), trajectories(g[3000:4000], null)
    ramp = trajectories(paths.astype(float), null)
    static = train_static(train, slice(None), low)
    repair = train_dynamic(train, seed, low)
    return train, test, ramp, (static, repair)


def audit_case(seed, *, null=False, low=.5):
    train, test, ramp, models = experiment(seed, null, low)
    rng = np.random.default_rng(seed + 1)
    iid = predict(models, test)
    critics = []
    for _ in range(2):
        pairs = rng.integers(len(train.load) // 2, size=len(train.load) // 2)
        rows = (2 * pairs[:, None] + [0, 1]).ravel()
        critics.append(train_static(train, rows, low).predict_proba(test.snapshot)[:, 1])
    # First half for probes. Reserve the other half for repair evaluation.
    probe = np.arange(len(test.load)) < len(test.load) // 2
    overlap = probe[::2] & (test.load[::2] - DRUG > LOW) & (test.load[::2] < HIGH)
    return {"id": iid, "id_weights": history_weights(test, low), "ramp": predict(models, ramp),
            "hysteresis": tuple((v[1::2] - v[::2])[overlap] for v in iid),
            "restricted": tuple(v[probe & (test.load < LOW)] for v in iid),
            "agreement": (iid[1], *critics)}


def performance(seed):
    train, test, ramp, models = experiment(seed)
    y, p, q = predict(models, test)
    mlp = train_mlp(train, seed, .5).predict_proba(test.snapshot)[:, 1]
    divided = y[1::2] != y[::2]
    out = {}
    for name, mask in [("all", np.ones_like(y, bool)), ("subcritical", test.load < LOW),
                       ("bistable", (test.load >= LOW) & (test.load <= HIGH)),
                       ("supercritical", test.load > HIGH), ("discordant", np.repeat(divided, 2))]:
        n_pairs = int(mask.sum() // 2)
        disagreements = int(divided[mask[::2]].sum())
        out[name] = dict(genotypes=n_pairs, resistance_rate=y[mask].mean(),
                         discordant_pairs=disagreements,
                         paired_accuracy_ceiling=1 - disagreements / (2 * n_pairs),
                         static_accuracy=((p[mask] >= .5) == y[mask]).mean(),
                         mlp_accuracy=((mlp[mask] >= .5) == y[mask]).mean(),
                         dynamic_accuracy=((q[mask] >= .5) == y[mask]).mean(),
                         static_brier=np.mean((p[mask] - y[mask])**2))
    i = 2 * np.flatnonzero(divided)[0]
    out["example"] = dict(disrupted=np.flatnonzero(test.snapshot[i, :N_GENES]),
                          post_load=test.load[i], snapshot_max_gap=abs(
                              test.snapshot[i] - test.snapshot[i+1]).max(),
                          early_x=test.early[i:i+2], final_x=test.final[i:i+2],
                          static_p=p[i:i+2], mlp_p=mlp[i:i+2], dynamic_p=q[i:i+2])
    out["train_genotypes"] = len(train.load) // 2
    out["majority_baseline_accuracy"] = max(y.mean(), 1 - y.mean())
    out["costly_mutation_ramp"] = {
        "k": list(range(2, 10)), "paths": 64,
        **{k: v.reshape(64, 8, 2).mean(axis=(0, 2)) for k, v in zip(
            ("mean_load", "truth_rate", "static_p", "dynamic_p"),
            (ramp.load, *predict(models, ramp)))},
    }
    return out


def skewed_noisy(seed):
    """Change prevalence by exact weighting, then vary assay noise at fixed prevalence."""
    low, repeats = SKEW_LOW, 64
    train, test, _, (static, _) = experiment(seed, low=low)
    weights = history_weights(test, low)
    y = test.target
    discordant = np.repeat(y[1::2] != y[::2], 2)

    def accuracy(correct):
        return dict(all=np.average(correct, weights=weights),
                    discordant=np.average(correct[discordant], weights=weights[discordant]))

    rng = np.random.default_rng(seed + 2)
    train_noise = rng.normal(size=len(train.load))
    test_noise = rng.normal(size=(repeats, len(y)))
    curve = []
    for sigma in (0., .25, .35, .50, .75, 1.):
        model = train_dynamic(train, seed, low, sigma * train_noise)
        observed = test.early + sigma * test_noise
        inputs = np.column_stack([np.tile(test.load, repeats), observed.ravel()])
        correct = (model.predict(inputs).reshape(observed.shape) == y).mean(axis=0)
        curve.append(dict(sigma_obs=sigma, dynamic_accuracy=accuracy(correct)))
    return {
        "history_weights": {"low": low, "high": 1 - low},
        "design": "Same genotype split, exact history weights in training and scoring. "
                  "Refit the tree at each sigma using additive Gaussian noise only on early x. "
                  "Independent test draws, common standard normals across sigma. Illustrative units.",
        "test_draws_per_history": repeats,
        "static_accuracy_ceiling": dict(all=1 - discordant.mean() * (1 - low), discordant=low),
        "static_accuracy": accuracy(static.predict(test.snapshot) == y),
        "mlp_accuracy": accuracy(train_mlp(train, seed, low).predict(test.snapshot) == y),
        "noise_sweep": curve,
    }


def run(seed=2026):
    return {"seed": seed, "model": "24 gene bits -> 6 assemblies -> serial fitness and hidden cubic stress memory",
            "budget": dict(E_tot=E_TOT, housekeeping=HOUSEKEEPING, L_c=CAPACITY,
                           drug_increment=DRUG, post_load_folds=[LOW, HIGH]),
            "dynamics": "Precondition at loads 0.60 and 0.90, equilibrate at genotype load, "
                        "then increase load by drug. Buffer b recruits up to 0.025 per step. "
                        "dx/dt = x - x^3 + 4 (b + 2 (load - b) - 0.78). Early x after three "
                        "steps of size 0.06. Resistance if asymptotic x > 0.",
            "perturbations": severity(seed), "epistasis": epistasis(),
            "equilibrium_cycle": load_cycle(), "relaxation_ramp": relaxation_ramp(),
            "held_out": performance(seed), "skewed_noisy": skewed_noisy(seed),
            "scope": ["Bounded upper-tail amplification does not establish a power law.",
                      "Held-out core uses equal history weights. Each ceiling is specific to its assay and design.",
                      "Logistic and tanh MLP use identical pre-drug genes and assemblies. "
                      "The tree uses post-load and early slow-state measurement.",
                      "Monostable stratum labels are constant. Overall accuracy tests separation across regimes."]}


if __name__ == "__main__":
    save_result("exp1_energy_hierarchy", run())
