"""Guide-disjoint and cross-readout validation of the GSE116198 summaries."""

import argparse
from collections import Counter, defaultdict
import gzip
from itertools import combinations, islice, product
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

if __package__:
    from . import exp1_gi_confrontation as gi
    from .common import ROOT, render, save_result
else:
    import exp1_gi_confrontation as gi
    from common import ROOT, render, save_result

SEED = 2026
READOUTS = ("sgRNA", "Triple", "Barcode")
THRESHOLDS = (.05, .10)
EXAMPLES = {
    "K562": (("MFAP1", "UBA2"), ("BNIP1", "MED10"), ("BNIP1", "SNAPC1"),
             ("MRPS11", "MRPL16"), ("NUDC", "MRPL16")),
    "Jurkat": (("C9orf114", "BDP1"), ("GEMIN2", "BDP1")),
}


def read_table(path):
    """Decode each guide ID once and let NumPy parse the numeric columns in one pass."""
    ids, left, right = {}, [], []

    def rows(stream):
        for line in stream:
            pair, _, values = line.partition(b"\t")
            if not pair and not values.strip():
                continue
            a, b = pair.split(b"++")
            left.append(ids.setdefault(a, len(ids)))
            right.append(ids.setdefault(b, len(ids)))
            values = values.rstrip(b"\r\n")
            if b"\t\t" in values or values.startswith(b"\t") or values.endswith(b"\t"):
                values = b"\t".join(v or b"nan" for v in values.split(b"\t"))
            yield values

    with gzip.open(path) as stream:
        header = [line.decode().rstrip("\r\n").split("\t")[1:] for line in islice(stream, 3)]
        columns = list(zip(*header, strict=True))
        wanted = [(h, read + " Sequencing", r)
                  for h in gi.HOSTS for read in READOUTS for r in gi.CHANNELS]
        if any(columns.count(c) != 1 for c in wanted):
            raise ValueError("Missing or duplicated sequencing channel")
        data = np.loadtxt(rows(stream), delimiter="\t", comments=None, ndmin=2)
    if data.shape != (len(left), len(columns)):
        raise ValueError("Malformed guide-pair table")
    layout = np.array([columns.index(c) for c in wanted]).reshape(len(gi.HOSTS), -1, 3)
    return GuideRows([g.decode() for g in ids], left, right), data, layout


def partition_guides(guides, available):
    """Return 0 for excluded IDs, 1 or 2 for consecutive halves within each symbol."""
    groups = defaultdict(list)
    for i in np.flatnonzero(available):
        groups[guides[i].partition("_")[0]].append(i)
    half = np.zeros(len(guides), dtype=np.int8)
    for indices in groups.values():
        if len(indices) >= 2:
            indices.sort(key=guides.__getitem__)
            cut = len(indices) // 2
            half[indices[:cut]] = 1
            half[indices[cut:]] = 2
    return half


def means(keys, values, size):
    """Equal weight per complete row, including both orientations."""
    counts = np.bincount(keys, minlength=size)
    sums = np.column_stack([np.bincount(keys, channel, minlength=size) for channel in values])
    sums[counts == 0] = np.nan
    return sums / np.maximum(1, counts[:, None])


class GuideRows:
    """Guide and gene indices shared by all channels. Controls follow the last gene."""

    def __init__(self, guides, left, right):
        self.guides = guides
        symbols = [g.partition("_")[0] for g in guides]
        self.genes = np.array(sorted(set(symbols) - {"negative"}))
        self.control = len(self.genes)
        index = {g: i for i, g in enumerate(self.genes)}
        self.gene = np.array([index.get(g, self.control) for g in symbols], dtype=np.int32)
        self.left = np.asarray(left, dtype=np.int32)
        self.right = np.asarray(right, dtype=np.int32)
        a, b = self.gene[self.left], self.gene[self.right]
        self.lo, self.hi = np.minimum(a, b), np.maximum(a, b)
        self.key = self.lo * (self.control + 1) + self.hi

    def screen(self, values, valid):
        n = self.control
        controls = valid & (self.lo == n)
        if not controls.any():
            raise ValueError("Missing complete negative pairs")
        baseline = np.median(values[:, controls], axis=1)
        table = means(self.key[valid], values[:, valid], (n + 1)**2).reshape(n + 1, n + 1, 3)
        single = table[:n, n] - baseline
        available = np.isfinite(single[:, 0])
        i, j = np.triu_indices(n, 1)
        keep = available[i] & available[j] & np.isfinite(table[i, j, 0])
        i, j = i[keep], j[keep]
        coverage = dict(complete_rows=valid.sum(), negative_rows=controls.sum(),
                        negative_median=baseline, genes=available.sum(), pairs=len(i))
        return gi.Screen(self.genes, single, i, j, table[i, j] - baseline, coverage)

    def guide_screens(self, values):
        valid = np.isfinite(values).all(axis=0)
        full = self.screen(values, valid)
        singles = valid & (self.hi == self.control) & (self.lo != self.control)
        left, right = self.left[singles], self.right[singles]
        target = np.where(self.gene[left] == self.control, right, left)
        control = np.where(target == left, right, left)
        guide_single = means(target, values[:, singles], len(self.guides))
        available = np.isfinite(guide_single[:, 0])
        counts = np.bincount(self.gene[available], minlength=self.control)
        available[control] = True
        half = partition_guides(self.guides, available)
        screens = {"full": full}
        used = []
        for k in (1, 2):
            mask = valid & (half[self.left] == k) & (half[self.right] == k)
            used.append(np.union1d(self.left[mask], self.right[mask]))
            screen = self.screen(values, mask)
            screen.coverage.update(target_guides=((half == k) & (self.gene != self.control)).sum(),
                                   negative_guides=((half == k) & (self.gene == self.control)).sum())
            screens[f"S{k}"] = screen
        coverage = dict(genes_by_complete_guide_count=Counter(counts),
                        genes_with_two_or_more_guides=(counts >= 2).sum(),
                        shared_guide_ids=len(np.intersect1d(*used)),
                        screens={name: s.coverage for name, s in screens.items()})
        return screens, coverage, half, guide_single - full.coverage["negative_median"]

    def examples(self, host, values, screens, half, guide_single):
        """Keep mixed halves and singleton genes visible in the all-combination audit."""
        baseline = screens["full"].coverage["negative_median"]
        valid = np.isfinite(values).all(axis=0)
        output = {}
        for a, b in EXAMPLES[host]:
            u, v = [np.flatnonzero(self.genes == g).item() for g in (a, b)]
            row = {}
            for name, s in screens.items():
                pos = (s.i == min(u, v)) & (s.j == max(u, v))
                row[name] = (dict(gain=s.double[pos][0] - s.single[u], gamma_B=s.single[v])
                             if pos.any() else None)
            pairs = []
            subset = valid & (self.lo == min(u, v)) & (self.hi == max(u, v))
            left, right, doubles = self.left[subset], self.right[subset], values[:, subset]
            for x, y in product(np.flatnonzero(self.gene == u), np.flatnonzero(self.gene == v)):
                match = ((left == x) & (right == y)) | ((left == y) & (right == x))
                item = dict(A=self.guides[x], B=self.guides[y], half_A=half[x], half_B=half[y],
                            rows=match.sum(), gain=None, gamma_B=None)
                if match.any() and np.isfinite(guide_single[[x, y]]).all():
                    ab = doubles[:, match].mean(axis=1) - baseline
                    item.update(gain=ab - guide_single[x], gamma_B=guide_single[y])
                pairs.append(item)
            row["guide_pairs"] = pairs
            output[a + "+" + b] = row
        return output


def rate(k, n):
    return k / n if n else None


def directed(screen):
    """Rows are background A, columns are B. Missing directions stay untestable."""
    gain = np.full((len(screen.genes), len(screen.genes)), np.nan)
    for i, j in ((screen.i, screen.j), (screen.j, screen.i)):
        gain[i, j] = (screen.double[:, :2] - screen.single[i, :2]).min(axis=1)
    harmful = (screen.single[:, :2] <= -.15).all(axis=1)
    return gain, harmful & np.isfinite(gain)


def replication(discovered, target, threshold):
    gain, eligible = target
    testable = discovered & np.isfinite(gain)
    strict = testable & eligible & (gain >= threshold)
    positive = testable & (gain > 0)
    n = testable.sum()
    return dict(discovered=discovered.sum(), testable=n, harmful_B=(testable & eligible).sum(),
                strict=strict.sum(), strict_fraction=rate(strict.sum(), n),
                directional=positive.sum(), directional_fraction=rate(positive.sum(), n))


def permutation_null(strata, discovery, confirmation):
    """Exact overlap expectations for uniform and fixed-point-free B permutations."""
    size = np.bincount(strata)
    first = np.bincount(strata[discovery], minlength=len(size))
    second = np.bincount(strata[confirmation], minlength=len(size))
    observed = np.bincount(strata[discovery & confirmation], minlength=len(size))

    def summarize(use, exclude_self):
        n, d, c, hits = size[use], first[use], second[use], observed[use]
        expected = ((d * c - hits) / (n - 1) if exclude_self else d * c / n).sum()
        ratio = rate(expected, hits.sum())
        return dict(strata=use.sum(), eligible=n.sum(), S1=d.sum(), S2=c.sum(), dual=hits.sum(),
                    observed_rate=rate(hits.sum(), n.sum()), expected_dual=expected,
                    null_rate=rate(expected, n.sum()), null_confirmation=rate(expected, d.sum()),
                    observed_confirmation=rate(hits.sum(), d.sum()),
                    fdr_proxy=min(1., ratio) if ratio is not None else None)

    return dict(permuted=summarize(size > 0, False), no_self_match=summarize(size > 1, True))


def rescue(screens):
    full, first, second = (directed(screens[k]) for k in ("full", "S1", "S2"))
    both = (np.minimum(first[0], second[0]), first[1] & second[1])
    u, v = np.nonzero(both[1])
    severity = screens["S2"].single[v, :2].mean(axis=1)
    _, bins = np.unique(np.floor(-severity / .05), return_inverse=True)
    strata = u * len(screens["S2"].genes) + bins
    output = {}
    for threshold in THRESHOLDS:
        f, d, c = [eligible & (gain >= threshold)
                   for gain, eligible in (full, first, second)]
        output[f"{threshold:.2f}"] = dict(
            S1_to_S2=replication(d, second, threshold),
            S2_to_S1=replication(c, first, threshold),
            full_to_S2=replication(f, second, threshold),
            full_to_both=replication(f, both, threshold),
            full_and_S1_to_S2=replication(f & d, second, threshold),
            empirical_null=permutation_null(strata, d[u, v], c[u, v]),
        )
    return output


def common_pairs(first, second):
    """Align unordered gene pairs before splitting, even when coverage differs."""
    def keys(s):
        return s.i * len(s.genes) + s.j

    if not np.array_equal(first.genes, second.genes):
        raise ValueError("Mismatched gene indices")
    _, p, q = np.intersect1d(keys(first), keys(second), assume_unique=True, return_indices=True)
    return tuple(gi.Screen(s.genes, s.single, s.i[ix], s.j[ix], s.double[ix], s.coverage)
                 for s, ix in ((first, p), (second, q)))


def fit_marginals(screen, train, test):
    a, b, y = screen.a[:, 2], screen.b[:, 2], screen.double[:, 2]
    design = gi.quadratic(a, b)
    beta = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
    x = gi.features(a, b)
    scale = StandardScaler().fit(x[train])
    net = MLPRegressor(hidden_layer_sizes=(12,), activation="relu", batch_size=2048,
                       learning_rate_init=.01, early_stopping=True, n_iter_no_change=3,
                       tol=.0002, random_state=SEED)
    net.fit(scale.transform(x[train]), y[train])
    return dict(observed=y[test], quadratic=design[test] @ beta,
                mlp=net.predict(scale.transform(x[test])))


def selected_tails(source, target):
    """Only the selecting half determines the masks and the direct transfer reference."""
    size = abs(source["observed"] - source["quadratic"])

    def score(mask):
        x, y = source["observed"][mask], target["observed"][mask]
        reference = gi.metrics(y, x)
        mlp = gi.metrics(y, target["mlp"][mask])
        gap = (reference["r2"] - mlp["r2"]) if reference["r2"] is not None else None
        return dict(n=mask.sum(), source_sd=x.std(), target_sd=y.std(),
                    double_pearson=gi.corr(x, y), source_double=reference, mlp=mlp,
                    quadratic=gi.metrics(y, target["quadratic"][mask]), r2_gap_to_mlp=gap)

    q95, q99 = np.quantile(size, [.95, .99])
    return dict(absolute_quadratic_cutoffs=[q95, q99], all=score(np.ones(len(size), dtype=bool)),
                top_5pct=score(size >= q95), top_1pct=score(size >= q99))


@threadpool_limits.wrap(limits=1, user_api="blas")
def prediction(first, second):
    output = {}
    for split, train, test in gi.splits(first):
        one, two = (fit_marginals(s, train, test) for s in (first, second))
        train_genes = np.union1d(first.i[train], first.j[train])
        test_genes = np.union1d(first.i[test], first.j[test])
        output[split] = dict(
            n_train=len(train), n_test=len(test), n_omitted=len(first.i) - len(train) - len(test),
            train_genes=len(train_genes), test_genes=len(test_genes),
            shared_genes=len(np.intersect1d(train_genes, test_genes)),
            S1_to_S2=selected_tails(one, two), S2_to_S1=selected_tails(two, one))
    return output


def residuals(screen):
    """Readout concordance is descriptive. Refit on identical rows for every channel."""
    output = np.empty_like(screen.double)
    for k, (a, b, y) in enumerate(zip(screen.a.T, screen.b.T, screen.double.T)):
        x = gi.quadratic(a, b)
        output[:, k] = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return output


def readout_comparison(screens, residual):
    concordance = {}
    for a, b in combinations(READOUTS, 2):
        concordance[a + "_vs_" + b] = dict(
            double_pearson=gi.corr(screens[a].double[:, 2], screens[b].double[:, 2]),
            residual_pearson=gi.corr(residual[a][:, 2], residual[b][:, 2]))
    calls = {k: directed(s) for k, s in screens.items()}
    rescue_rates, strong = {}, {}
    for threshold in THRESHOLDS:
        key = f"{threshold:.2f}"
        hits = {k: eligible & (gain >= threshold) for k, (gain, eligible) in calls.items()}
        primary = hits["sgRNA"]
        n = primary.sum()
        rescue_rates[key] = dict(discovered=n)
        for name, mask in (("Triple", hits["Triple"]), ("Barcode", hits["Barcode"]),
                           ("both", hits["Triple"] & hits["Barcode"])):
            k = (primary & mask).sum()
            rescue_rates[key][name] = dict(strict=k, fraction=rate(k, n))
        strong[key] = {}
        for name, r in residual.items():
            mask = (r[:, :2] >= threshold).all(axis=1) | (r[:, :2] <= -threshold).all(axis=1)
            strong[key][name] = dict(n=mask.sum(), fraction=mask.mean())
    return dict(coverage={k: s.coverage for k, s in screens.items()}, concordance=concordance,
                rescue=rescue_rates, strong=strong)


METHOD = dict(
    seed=SEED,
    screens="Require all three sgRNA channels per row within a cell line. Pool both orientations "
            "with equal row weights. Center on the channel median of negative pairs. Full uses all "
            "complete rows as in Batch 2. A guide needs a complete single-control row. Within each "
            "gene with at least two eligible IDs, sort IDs and put the first floor(n/2) in G1 and "
            "the remainder in G2. Split negative IDs too. For each half use only rows with BOTH "
            "IDs in it, including for centering and singles. Require both singles and at least one "
            "complete cross-gene row for each unordered pair.",
    rescue="Count directed A+B with B <= -0.15 and gain AB-A >= threshold in both replicates. "
           "Strict confirmation repeats both criteria. Directional requires only both gains > 0. "
           "Fractions use testable discoveries before filtering on target B. Full contains S2, so "
           "full-to-half comparisons measure consistency and share data with discovery.",
    examples="Triples follow source channel order. S1 and S2 use their own controls. Individual "
             "guide combinations use all complete negative controls for that guide, pooling both "
             "orientations of the double. Half 0 means excluded. Null means untestable.",
    empirical_null="Condition on directions harmful in both halves. Within each A and 0.05-wide "
                   "bin of S2 B severity (negative mean of both replicates, bins anchored at zero), "
                   "permute S2 B labels keeping replicate vectors together. Exact expected dual "
                   "count sums d*c/n across bins of size n with d S1 and c S2 calls. No-self-match "
                   "uses (d*c - observed overlap)/(n-1) and omits singleton bins throughout. "
                   "Null rate divides by eligible directions, null confirmation by conditional "
                   "S1 calls. FDR proxy is expected/observed dual hits capped at one, undefined "
                   "without hits. Assumes exchangeability within strata. Sparse strata, genuine "
                   "effects in the margins and shared genes limit this estimate. No FDR guarantee.",
    prediction="Use supplied averages on aligned unordered pairs. Hold out 20% of pairs or 30% "
               "of genes and omit mixed edges for gene holdout. Fit separately in each half on "
               "training pairs only. Select test tails solely by absolute source quadratic OLS "
               "residuals on [1, A+B, (A+B)^2, A*B]. Predict target doubles from target singles "
               "using quadratic OLS or a seeded 12-unit ReLU MLP on standardized sum, absolute "
               "difference, product, min and max. Also transfer the observed source double "
               "directly. R2 gap equals direct transfer R2 minus MLP R2.",
    readouts="Intersect complete rows for all nine channels within each line before computing "
             "any means or controls. Pearson correlations use supplied averages and separate "
             "all-pair quadratic fits. Rescue repeats both criteria per readout. Strong requires "
             "same-sign quadratic residuals at or beyond threshold in both replicate-specific "
             "fits. Host context compares only matched unordered pairs across lines.",
)


@threadpool_limits.wrap(limits=1, user_api="blas")
def analyze(rows, data, layout):
    lines, readouts, residual = {}, {}, {}
    for host, columns in zip(gi.HOSTS, layout, strict=True):
        values = data.T[columns]
        screens, coverage, half, singles = rows.guide_screens(values[0])
        first, second = common_pairs(screens["S1"], screens["S2"])
        coverage["shared_pairs"] = len(first.i)
        complete = np.isfinite(values).all(axis=(0, 1))
        readouts[host] = {r: rows.screen(channel, complete)
                          for r, channel in zip(READOUTS, values, strict=True)}
        residual[host] = {r: residuals(s) for r, s in readouts[host].items()}
        lines[host] = dict(coverage=coverage, rescue=rescue(screens),
                           examples=rows.examples(host, values[0], screens, half, singles),
                           prediction=prediction(first, second),
                           cross_readout=readout_comparison(readouts[host], residual[host]))
    context = {r: gi.host_context({h: readouts[h][r] for h in gi.HOSTS},
                                  {h: residual[h][r] for h in gi.HOSTS}) for r in READOUTS}
    return dict(
        source=dict(accession="GSE116198", file=gi.FILE, url=gi.URL, channels=gi.CHANNELS,
                    readouts=[r + " Sequencing" for r in READOUTS], rows=len(data),
                    genes=len(rows.genes), guide_ids=len(rows.guides)),
        method=METHOD, cell_lines=lines, host_context=context,
        scope=[
            "Disjoint IDs remove direct guide reuse. Both halves still share a screen and can "
            "share systematic errors. Different guide efficacy can change the measured phenotype.",
            "Direct transfer measures agreement across guides and sets no biological upper bound. "
            "The target-half marginal models have access to target guide effects through singles.",
            "Readouts share guide constructs and experimental material. Concordance across them "
            "cannot establish independent biological replication or rule out off-target effects.",
        ])


def run(data_dir=ROOT / "data_cache", download=False):
    return analyze(*read_table(gi.cached_file(data_dir, download)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_cache")
    parser.add_argument("--download", action="store_true", help="Fetch missing input from GEO")
    args = parser.parse_args()
    result = run(args.data_dir, args.download)
    save_result("exp1_gi_validation", result)
    print(render({host: line["examples"] for host, line in result["cell_lines"].items()}), end="")
