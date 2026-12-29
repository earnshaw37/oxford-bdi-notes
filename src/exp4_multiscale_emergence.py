"""A finite-capacity, bistable tissue exposed to a transient keratinocyte edge."""

from collections import Counter

import numpy as np
from scipy.ndimage import label
from scipy.stats import rankdata

if __package__:
    from .common import save_result
    from .exp1_energy_hierarchy import FOLD, GAIN, MID, attractor, drive
else:
    from common import save_result
    from exp1_energy_hierarchy import FOLD, GAIN, MID, attractor, drive


N, DT, PULSE, FOLLOW = 20, .2, 8, 320
DEMAND, CAPACITY, DECAY = .77, .71, 1.6
COUPLING, NEAR, FAR, SIGMA = .36, .032, .008, .15
EARLY = 6
ACTIONS = ("niche_repair", "interior_stress_reduction", "resource_reserve_boost",
           "no_intervention")
AXES = (-2, -1)


def local_drive(load, capacity=CAPACITY):
    """Fast allocation to folding, with unserved demand weighted twice as in Exp 1."""
    return drive(load, np.minimum(load, capacity))


BASAL = local_drive(DEMAND)
LOW, HIGH = (float(attractor(BASAL, sign)) for sign in (-1, 1))


def niche(amplitude):
    return amplitude * np.exp(-np.arange(N) / DECAY)


def laplacian(x):
    """Sum fluxes on undirected bonds. There are no bonds across the exterior."""
    lap = np.zeros_like(x)
    dx = np.diff(x, axis=-1)
    lap[..., :-1] += dx
    lap[..., 1:] -= dx
    dy = np.diff(x, axis=-2)
    lap[..., :-1, :] += dy
    lap[..., 1:, :] -= dy
    return lap


def step(x, h, coupling, dt=DT):
    x += dt * (x * (1 - x*x) + h + coupling * laplacian(x))


def phase_grid(dt):
    """Uniform deterministic rows stay identical. Integrate one row per grid point."""
    loads = np.arange(18, 61, 3) / 1000
    couplings = np.arange(3, 40, 3) / 100
    amps, d = (v.reshape(-1, 1, 1) for v in np.meshgrid(loads, couplings))
    x = np.full((amps.size, 1, N), LOW)
    h = local_drive(DEMAND + niche(amps))
    for _ in range(round(PULSE / dt)):
        step(x, h, d, dt)
    start = x[:, 0].copy()
    crossings = np.full((len(x), 2), np.nan)
    for t in range(1, round(FOLLOW / dt) + 1):
        step(x, BASAL, d, dt)
        reached = x[:, 0, [4, 14]] > 0
        crossings[reached & np.isnan(crossings)] = t * dt
        if t == round((FOLLOW - 40) / dt):
            late = x.copy()
    drift = np.max(abs(x - late))
    if not np.isfinite(drift) or drift > 1e-7:
        raise RuntimeError("Unsettled front, extend follow-up before classifying")
    grid = []
    for i, (before, after, times) in enumerate(zip(start, x[:, 0], crossings, strict=True)):
        if i % len(loads) == 0:
            grid.append([])
        depth = int((after > 0).sum())
        if not np.array_equal(after > 0, np.arange(N) < depth):
            raise RuntimeError("Detached region in the uniform phase grid")
        phase = "recovery" if depth == 0 else "runaway" if depth == N else "pinned"
        # Mean residual elevation relative to the same tissue at withdrawal.
        residual = after.mean() - LOW
        retention = 0. if abs(residual) < 1e-12 else residual / (before.mean() - LOW)
        grid[-1].append(dict(phase=phase, final_high_fraction=depth / N,
                             invasion_depth=depth, withdrawal_high_fraction=(before > 0).mean(),
                             withdrawal_edge_x=before[0], final_edge_x=after[0],
                             hysteresis_retention=retention,
                             passage_times=times if depth == N else None,
                             front_velocity=10 / (times[1] - times[0]) if depth == N else 0.))
    return dict(loads=loads, couplings=couplings, grid=grid, max_late_change=drift,
                phase_counts=dict(Counter(c["phase"] for row in grid for c in row)))


def mechanism_controls():
    """Remove coupling or the capacity constraint in the same pulse assay."""
    controls = {}
    for name, d, capacity in (("reference", COUPLING, CAPACITY), ("isolated", 0., CAPACITY),
                              ("unconstrained", COUPLING, np.inf)):
        h = local_drive(DEMAND, capacity)
        x = np.full((N, N), float(attractor(h, -1)))
        pulse = local_drive(DEMAND + niche(.048), capacity)
        for _ in range(round(PULSE / DT)):
            step(x, pulse, d)
        before = (x > 0).mean()
        for _ in range(round(FOLLOW / DT)):
            step(x, h, d)
        controls[name] = dict(coupling=d, basal_drive=h, withdrawal_high_fraction=before,
                              final_high_fraction=(x > 0).mean())
    return dict(amplitude=.048, **controls)


def phase_diagram(seed):
    results = phase_grid(DT)
    refined = phase_grid(DT / 2)

    def depths(result):
        return np.array([[c["invasion_depth"] for c in row] for row in result["grid"]])

    # Perturb the pinned regime along both spatial axes during the pulse.
    x = stochastic_pulse(local_drive(DEMAND + niche(.048)), 32, .04, seed, coupling=.12)[1]
    for _ in range(round(FOLLOW / DT)):
        step(x, BASAL, .12)
    return dict(**results, half_step_depth_changes=np.count_nonzero(depths(results) != depths(refined)),
                controls=mechanism_controls(),
                method="Rows increase in coupling and columns in pulse amplitude. Depth counts "
                       "contiguous high columns. Velocity uses first passage of columns 5 and 15 "
                       "after withdrawal, zero without traversal. Retention is residual mean "
                       "elevation above the initial state divided by elevation at withdrawal. "
                       "Values above one indicate amplification. Compare the last 40 time units.",
                pinned_check=dict(coupling=.12, amplitude=.048, sigma_micro=.04, seed=seed,
                                  trials=len(x), final_fractions=(x > 0).mean(axis=AXES),
                                  mean_profile=x.mean(axis=(0, 1)),
                                  furthest_high_column=np.flatnonzero((x > 0).any(axis=(0, 1)))[-1]+1))


def stochastic_pulse(h, trials, sigma, seed, coupling=COUPLING, dt=DT):
    """Use the same microscopic innovations across treatment arms within a trial."""
    rng = np.random.default_rng(seed)
    # h has one row of spatial drives per arm, repeated over trials and edge sites.
    h = np.asarray(h).reshape(-1, 1, 1, N)
    x = np.full((len(h), trials, N, N), LOW)
    for t in range(1, round(PULSE / dt) + 1):
        step(x, h, coupling, dt)
        x += sigma * np.sqrt(dt) * rng.standard_normal(x.shape[1:])
        if t == round(EARLY / dt):
            early = x.copy()
    return early.reshape(-1, N, N), x.reshape(-1, N, N)


def resolve(initial, dt=DT):
    """Follow each tissue until all sites settle close to the same stable root."""
    x = initial.copy()
    indices = np.arange(len(x))
    runaway = np.zeros(len(x), dtype=bool)
    for t in range(1, round(FOLLOW / dt) + 1):
        step(x, BASAL, COUPLING, dt)
        if t % 10 == 0:
            high = (abs(x - HIGH) < .001).all(axis=AXES)
            low = (abs(x - LOW) < .001).all(axis=AXES)
            runaway[indices[high]] = True
            keep = ~(high | low)
            if not keep.any():
                return runaway
            if not keep.all():
                x, indices = x[keep], indices[keep]
    raise RuntimeError("Mixed or unresolved tissue in the binary nucleation assay")


def wilson_interval(p, trials):
    z = 1.96
    centre = p + z*z / (2*trials)
    radius = z * np.sqrt((p*(1-p) + z*z / (4*trials)) / trials)
    return np.clip(np.array([centre - radius, centre + radius]) / (1 + z*z / trials), 0, 1)


def nucleation(seed, trials=128):
    curve = []
    for sigma in (0., .05, .1, .125, .15, .175, .2, .225, .25):
        row = dict(sigma_micro=sigma)
        for key, amp in (("near", NEAR), ("far", FAR)):
            _, pulse = stochastic_pulse(local_drive(DEMAND + niche(amp)), trials, sigma, seed)
            events = resolve(pulse)
            row[key] = events.mean()
            row[key + "_events"] = events.sum()
            row[key + "_interval_95"] = wilson_interval(events.mean(), trials)
            row[key + "_mean_withdrawal_fraction"] = (pulse > 0).mean()
        curve.append(row)
    crossing = next((i for i, r in enumerate(curve) if r["near"] >= .5), None)
    bracket = [r["sigma_micro"] for r in curve[crossing-1:crossing+1]] if crossing else None
    return dict(seed=seed, trials=trials, near_amplitude=NEAR, far_amplitude=FAR, curve=curve,
                half_probability_bracket=bracket,
                method="Common Gaussian draws across amplitudes and noise levels. The first "
                       "sampled crossing of one half brackets a finite-trial threshold. "
                       "Pointwise 95% Wilson intervals. Stop "
                       "when all cells are within 0.001 of the same stable root after withdrawal.")


def cluster_fraction(tissues):
    """Largest four-connected positive component as a fraction of the tissue."""
    fractions = []
    for x in tissues:
        ids, count = label(x > 0)
        size = np.bincount(ids.ravel())[1:].max() if count else 0
        fractions.append(size / x.size)
    return np.array(fractions)


def readouts(tissues):
    # Marginalize a uniformly sampled cell exactly, without treating locations
    # as independent trials. Scale the cluster area in units of one edge layer.
    edge = tissues[:, :, 0].mean(axis=1)
    return dict(single_cell=tissues.reshape(len(tissues), -1), bulk=tissues.mean(axis=AXES),
                interface=edge + N * cluster_fraction(tissues))


def auc(scores, events):
    """Mann-Whitney probability with half credit for ties and equal tissue weights."""
    scores = scores.reshape(len(events), -1)
    ranks = rankdata(scores).reshape(scores.shape)
    n = ranks[events].size
    return (ranks[events].sum() - n * (n + 1) / 2) / (n * (ranks.size - n))


def early_warning(seed, trials=256):
    early, pulse = stochastic_pulse(local_drive(DEMAND + niche(NEAR)), trials, SIGMA, seed)
    events = resolve(pulse)
    scores = readouts(early)
    rng = np.random.default_rng(seed + 1)
    shuffled = rng.permuted(scores["single_cell"], axis=1).reshape(early.shape)
    controls = dict(shuffled_interface=readouts(shuffled)["interface"],
                    edge_only=early[:, :, 0].mean(axis=1), cluster_only=cluster_fraction(early),
                    marginal_high_fraction=(early > 0).mean(axis=AXES))
    # Resample whole tissues, keeping both predictors paired within a draw.
    gaps = []
    for _ in range(1000):
        ids = rng.integers(0, trials, trials)
        gaps.append(auc(scores["interface"][ids], events[ids]) - auc(scores["bulk"][ids], events[ids]))
    return dict(seed=seed, trials=trials, amplitude=NEAR, sigma_micro=SIGMA, time=EARLY,
                runaway_count=events.sum(), max_early_high_fraction=(early > 0).mean(axis=AXES).max(),
                auc={k: auc(s, events) for k, s in scores.items()},
                control_auc={k: auc(s, events) for k, s in controls.items()},
                paired_gap_interval_95=np.quantile(gaps, [.025, .975]),
                method="Higher stress predicts runaway. No fitted weights. Permute positions "
                       "within each tissue for the shuffle control. Percentile interval for "
                       "interface minus bulk AUC from 1000 paired tissue bootstrap draws.")


def information(counts):
    """Plug-in I(do(A);Y) in bits with a uniform intervention distribution."""
    channel = counts / counts.sum(axis=1, keepdims=True)
    i, j = np.nonzero(channel)
    return np.sum(channel[i, j] * np.log2(channel[i, j] / channel.mean(axis=0)[j])) / len(counts)


def quantize(values, bins):
    # Common pooled quantiles within a readout. Never choose cuts by class separation.
    cuts = np.quantile(values, np.arange(1, bins) / bins)
    codes = np.searchsorted(cuts, values.reshape(len(ACTIONS), -1))
    counts = np.array([np.bincount(row, minlength=bins) for row in codes])
    return dict(cuts=cuts, counts=counts, bits=information(counts))


def effective_information(seed, trials=192):
    edge = niche(NEAR)
    interior = np.arange(N) >= 2
    sensitivity = []
    for dose in (1, 2, 3, 4):
        # Match total instantaneous drive removed by the two distributed actions.
        reduction = dose * edge.sum() / interior.sum()
        boost = 2 * dose * edge.mean()
        h = np.stack([local_drive(DEMAND + 0*edge), local_drive(DEMAND + edge - reduction*interior),
                      local_drive(DEMAND + edge, CAPACITY + boost), local_drive(DEMAND + edge)])
        early, _ = stochastic_pulse(h, trials, SIGMA, seed)
        scores = readouts(early)
        channels = {k: quantize(s, 4) for k, s in scores.items()}
        bits = {k: c["bits"] for k, c in channels.items()}
        if dose == 2:
            reference = dict(bits=bits, channels=channels)
        sensitivity.append(dict(dose=dose, reduction=reduction, boost=boost, bits=bits,
                                eight_bin_bits={k: quantize(s, 8)["bits"] for k, s in scores.items()}))
    return dict(**reference, actions=ACTIONS, trials_per_action=trials, time=EARLY,
                amplitude=NEAR, sigma_micro=SIGMA, seed=seed, reference_dose=2,
                dose_sensitivity=sensitivity,
                method="Uniform actions from pulse onset. Remove edge, reduce demand beyond "
                       "the first two columns, raise capacity throughout, or leave unchanged. "
                       "Dose is total drive removed by either distributed action relative to "
                       "repair. Shared draws. Pooled quartiles per readout, with eight-bin "
                       "sensitivity. Rows are actions, columns ordered output bins. Single-cell "
                       "counts integrate over all sites. This compares observation channels "
                       "under the same interventions, without claiming gain over the full field.")


def disorder():
    """Keep the reserve histogram fixed and change whether a front can go around it."""
    capacity = np.full((2, N, N), CAPACITY)
    capacity[0, :, 6:8] = DEMAND
    capacity[1, 5:15, 6:10] = DEMAND
    x = np.full_like(capacity, LOW)
    h = local_drive(DEMAND + niche(.05), capacity)
    for _ in range(round(PULSE / DT)):
        step(x, h, COUPLING)
    # Matched restart removes the small continuous-state differences at withdrawal.
    matched = np.broadcast_to(x[0], x.shape)
    fields = np.concatenate([x, x, matched])
    post = local_drive(DEMAND, np.concatenate([capacity, capacity + .05, capacity]))
    for t in range(round(FOLLOW / DT)):
        if t == round((FOLLOW - 40) / DT):
            late = fields.copy()
        step(fields, post, COUPLING)
    final = (fields > 0).mean(axis=AXES)
    return dict(amplitude=.05, background_capacity=CAPACITY, patch_capacity=DEMAND,
                patch_cells=(capacity[0] > CAPACITY).sum(), initial_high_fraction=(x[0] > 0).mean(),
                withdrawal_means=x.mean(axis=AXES), withdrawal_cluster_fractions=cluster_fraction(x),
                withdrawal_high_fractions=(x > 0).mean(axis=AXES), blocked_final_fraction=final[0],
                open_final_fraction=final[1], sustained_boost=.05, boosted_fractions=final[2:4],
                boost_effects=final[2:4] - final[:2], identical_restart_fractions=final[4:],
                max_late_change=np.max(abs(fields - late)),
                method="Order is spanning band, then bypassable patch. Fixed throughout the "
                       "pulse and follow-up. After withdrawal, compare ordinary capacity with "
                       "a sustained uniform boost. In a separate restart, give both geometries "
                       "the identical withdrawal field from the spanning band.")


def run(seed=2026):
    return dict(design=dict(seed=seed, size=N, dt=DT, pulse_duration=PULSE, follow_up=FOLLOW,
                            demand=DEMAND, capacity=CAPACITY, gain=GAIN, midpoint=MID,
                            fold_drive=FOLD, decay_length=DECAY, basal_drive=BASAL,
                            low_root=LOW, high_root=HIGH, reference_coupling=COUPLING,
                            dynamics="Euler-Maruyama with no-flux boundaries. Independent additive "
                                     "Gaussian cell noise during the pulse only. High means x > 0. "
                                     "Interface score is mean edge stress plus largest four-connected "
                                     "high fraction times lattice width. Dimensionless synthetic tissue."),
                phase_diagram=phase_diagram(seed), noise_nucleation=nucleation(seed + 1),
                early_warning=early_warning(seed + 2), effective_information=effective_information(seed + 4),
                quenched_disorder=disorder())


if __name__ == "__main__":
    save_result("exp4_multiscale_emergence", run())
