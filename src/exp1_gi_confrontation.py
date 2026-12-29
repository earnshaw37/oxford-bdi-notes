"""Marginal fitness and interactions in the GSE116198 human CRISPRi screen."""

import argparse
from dataclasses import dataclass
from functools import cache
import gzip
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
import zlib

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

if __package__:
    from .common import ROOT, save_result
else:
    from common import ROOT, save_result

FILE = "GSE116198_sgRNA_pair_phenotypes.txt.gz"
URL = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE116nnn/GSE116198/suppl/{FILE}"
HOSTS = ("Jurkat", "K562")
CHANNELS = ("Replicate 1", "Replicate 2", "Replicate average")
SEED = 2026


def cached_file(data_dir, download=False):
    path = Path(data_dir) / FILE
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f"Missing {FILE}. Supply --data-dir or use --download.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            target = Path(temp) / FILE
            urlretrieve(URL, target)
            # Read through the trailer so truncation and CRC errors fail before publication.
            try:
                with gzip.open(target) as stream:
                    if not stream.read(1):
                        raise ValueError(f"Empty GEO download for {FILE}")
                    while stream.read(1 << 20):
                        pass
            except (EOFError, gzip.BadGzipFile, zlib.error) as error:
                raise ValueError(f"Invalid GEO download for {FILE}") from error
            target.replace(path)
    return path


@dataclass
class Screen:
    """All arrays use the same alphabetic gene index across cell lines."""

    genes: np.ndarray
    single: np.ndarray  # rows without complete single controls are NaN
    i: np.ndarray
    j: np.ndarray
    double: np.ndarray
    coverage: dict

    @property
    def a(self):
        return self.single[self.i]

    @property
    def b(self):
        return self.single[self.j]


def read_blocks(stream, genes):
    """Stream the six requested fields. Retain only a block of guide rows at once."""
    headers = [line.decode().rstrip("\r\n").split("\t") for line in islice(stream, 3)]
    columns = list(zip(*headers, strict=True))
    wanted = [(host, "sgRNA Sequencing", rep) for host in HOSTS for rep in CHANNELS]
    if any(columns.count(c) != 1 for c in wanted):
        raise ValueError("Missing or duplicated sgRNA Sequencing channel")
    j1, j2, ja, k1, k2, ka = map(columns.index, wanted)

    @cache
    def gene_index(guide):
        symbol = guide.partition(b"_")[0].decode()
        return genes.setdefault(symbol, len(genes))

    while True:
        pairs, values = [], []
        for line in islice(stream, 65536):
            fields = line.rstrip(b"\r\n").split(b"\t")
            if not fields[0] and not any(fields):
                continue
            if len(fields) != len(columns):
                raise ValueError("Malformed sgRNA phenotype row")
            left, right = fields[0].split(b"++")
            pairs.append((gene_index(left), gene_index(right)))
            values.append((fields[j1] or np.nan, fields[j2] or np.nan, fields[ja] or np.nan,
                           fields[k1] or np.nan, fields[k2] or np.nan, fields[ka] or np.nan))
        if not pairs:
            break
        yield np.asarray(pairs).T, np.asarray(values, dtype=float).reshape(-1, 2, 3)


def row_counts(counts):
    return dict(negative_negative=counts[0, 0], single=counts[0, 1:].sum(),
                same_gene=counts[1:, 1:].trace(), cross_gene=np.triu(counts[1:, 1:], 1).sum(),
                total=counts.sum())


def aggregate(path):
    genes = {"negative": 0}
    # Track raw and complete row counts, with gene 0 reserved for controls.
    counts = np.zeros((3, 0, 0), dtype=np.int64)
    sums = np.zeros((2, 3, 0, 0))
    controls = [[], []]
    with gzip.open(path) as stream:
        for (left, right), block in read_blocks(stream, genes):
            extra = len(genes) - counts.shape[-1]
            if extra:
                padding = [(0, extra)] * 2
                counts = np.pad(counts, [(0, 0), *padding])
                sums = np.pad(sums, [(0, 0), (0, 0), *padding])
            lo, hi = np.minimum(left, right), np.maximum(left, right)
            np.add.at(counts[0], (lo, hi), 1)
            for h in range(2):
                values = block[:, h]
                valid = np.isfinite(values).all(axis=1)
                controls[h].append(values[valid & (hi == 0)])
                ids = lo[valid], hi[valid]
                np.add.at(counts[h + 1], ids, 1)
                for channel in range(3):
                    np.add.at(sums[h, channel], ids, values[valid, channel])

    symbols = np.array(sorted(set(genes) - {"negative"}))
    indices = np.array([genes[g] for g in symbols], dtype=int)
    screens = {}
    for h, host in enumerate(HOSTS):
        neg = np.concatenate(controls[h])
        if not len(neg):
            raise ValueError(f"Missing double-negative controls for {host}")
        baseline = np.median(neg, axis=0)
        n = counts[h + 1]
        means = np.divide(sums[h], n, out=np.full_like(sums[h], np.nan), where=n > 0)
        single = means[:, 0, indices].T - baseline
        available = np.isfinite(single).all(axis=1)
        i, j = np.triu_indices(len(symbols), k=1)
        u, v = indices[i], indices[j]
        ids = np.minimum(u, v), np.maximum(u, v)
        support = n[ids]
        keep = (support > 0) & available[i] & available[j]
        double = means.transpose(1, 2, 0)[ids][keep] - baseline
        coverage = dict(
            complete_rows=row_counts(n), excluded_incomplete_rows=counts[0].sum() - n.sum(),
            negative_median=baseline, n_single=available.sum(), n_double=len(double),
            pairs_missing_single=((support > 0) & ~keep).sum(),
            single_guide_rows_min_median_max=np.quantile(n[0, indices[available]], [0, .5, 1]),
            double_guide_rows_min_median_max=np.quantile(support[keep], [0, .5, 1]),
        )
        screens[host] = Screen(symbols, single, i[keep], j[keep], double, coverage)
    return dict(rows=row_counts(counts[0]), genes=len(symbols)), screens


def quantiles(x):
    median, q95, q99 = np.quantile(x, [.5, .95, .99])
    return dict(median=median, q95=q95, q99=q99, q99_over_median=q99 / median if median else None)


def corr(x, y):
    if len(x) < 2 or not np.ptp(x) or not np.ptp(y):
        return None
    return np.corrcoef(x, y)[0, 1]


def quadratic(a, b):
    return np.column_stack((np.ones_like(a), a + b, (a + b)**2, a * b))


def interactions(screen):
    """Descriptive fits use all pairs. Prediction below refits on training pairs only."""
    a, b, y = screen.a, screen.b, screen.double
    residual = np.empty_like(y)
    coefficients = []
    for k in range(3):
        x = quadratic(a[:, k], b[:, k])
        beta = np.linalg.lstsq(x, y[:, k], rcond=None)[0]
        residual[:, k] = y[:, k] - x @ beta
        coefficients.append(beta)

    def describe(r):
        return dict(absolute=quantiles(abs(r[:, 2])),
                    absolute_replicate_difference=quantiles(abs(r[:, 0] - r[:, 1])),
                    replicate_pearson=corr(r[:, 0], r[:, 1]))

    single = screen.single[np.isfinite(screen.single[:, 2])]
    return dict(
        k1_loss=quantiles(np.maximum(0, -single[:, 2])),
        k2_loss=quantiles(np.maximum(0, -y[:, 2])),
        single_noise=quantiles(abs(single[:, 0] - single[:, 1])),
        double_noise=quantiles(abs(y[:, 0] - y[:, 1])),
        additive=describe(y - (a + b)), quadratic=describe(residual),
        quadratic_coefficients=coefficients,
    ), residual


def rescue(screen):
    """A is the background. B is deleterious alone. Count each direction once."""
    i, j = screen.i, screen.j
    u, v = np.r_[i, j], np.r_[j, i]
    harmful = (screen.single[:, :2] <= -.15).all(axis=1)
    eligible = harmful[v]
    u, v = u[eligible], v[eligible]
    a, b = screen.single[u, :2], screen.single[v, :2]
    ab = np.tile(screen.double[:, :2], (2, 1))[eligible]
    gain = ab - a
    disagreement = abs(gain[:, 0] - gain[:, 1])
    floor = quantiles(disagreement)
    result = dict(eligible_directed=len(u), deleterious_genes=harmful.sum(),
                  absolute_gain_replicate_difference=floor, thresholds={})
    for threshold in (.05, .10):
        passes = gain >= threshold
        hits = np.flatnonzero(passes.all(axis=1))
        strongest = hits[np.argsort(-gain[hits].min(axis=1), kind="stable")[:5]]
        unordered = np.minimum(u[hits], v[hits]) * len(screen.genes) + np.maximum(u[hits], v[hits])
        result["thresholds"][f"{threshold:.2f}"] = dict(
            directed=len(hits), unordered=len(np.unique(unordered)),
            unique_A=len(np.unique(u[hits])), unique_B=len(np.unique(v[hits])),
            unique_genes=len(np.union1d(u[hits], v[hits])),
            one_replicate_only=np.logical_xor(*passes.T).sum(),
            both_above_noise_q95=(gain[hits].min(axis=1) > floor["q95"]).sum(),
            noise_spans_reversal=(disagreement >= threshold - b.max(axis=1)).sum(),
            examples=[dict(A=screen.genes[k1], B=screen.genes[k2], gamma_A=a[k],
                           gamma_B=b[k], gamma_AB=ab[k], gain=gain[k])
                      for k, k1, k2 in zip(strongest, u[strongest], v[strongest])],
        )
    return result


def host_context(screens, residuals):
    """Join by both gene IDs. Report separate union and intersection denominators."""
    def keys(s):
        return s.i * len(s.genes) + s.j

    first, second = (screens[h] for h in HOSTS)
    _, p, q = np.intersect1d(keys(first), keys(second), assume_unique=True, return_indices=True)
    x, y = residuals[HOSTS[0]][p], residuals[HOSTS[1]][q]
    mean_flip = x[:, 2] * y[:, 2] < 0
    replicated_flip = (x[:, :2] * y[:, :2] < 0).all(axis=1)

    def summarize(mask, flip=mean_flip):
        n = mask.sum()
        return dict(n=n, pearson=corr(x[mask, 2], y[mask, 2]), opposite_sign=flip[mask].sum(),
                    opposite_fraction=flip[mask].mean() if n else None)

    out = dict(all_shared=summarize(np.ones(len(p), dtype=bool)), thresholds={})
    for threshold in (.05, .10):
        def strong(r):
            return (r[:, :2] >= threshold).all(axis=1) | (r[:, :2] <= -threshold).all(axis=1)

        sx, sy = strong(x), strong(y)
        both = sx & sy
        out["thresholds"][f"{threshold:.2f}"] = dict(
            strong_in_host={HOSTS[0]: sx.sum(), HOSTS[1]: sy.sum()},
            strong_in_either=summarize(sx | sy), strong_in_both=summarize(both, replicated_flip),
        )
    return out


def splits(screen):
    """Gene holdout drops mixed edges entirely. Only single-gene measurements are inputs."""
    i, j = screen.i, screen.j
    order = np.random.default_rng(SEED).permutation(len(i))
    cut = len(order) // 5
    yield "pair_disjoint", order[cut:], order[:cut]
    genes = np.union1d(i, j)
    held = np.random.default_rng(SEED).permutation(genes)[:int(.30 * len(genes))]
    left, right = np.isin(i, held), np.isin(j, held)
    yield "gene_disjoint", np.flatnonzero(~left & ~right), np.flatnonzero(left & right)


def features(a, b):
    return np.column_stack((a + b, abs(a - b), a * b, np.minimum(a, b), np.maximum(a, b)))


def metrics(y, prediction):
    mse = np.mean((y - prediction)**2)
    return dict(r2=1 - mse / np.var(y) if np.ptp(y) else None, rmse=np.sqrt(mse))


def replicate_selected_tails(screen, train, test, mlp):
    """Select on just one replicate's deviation and evaluate against the other."""
    result = {}
    for k, key in enumerate(("rep1_select_rep2_score", "rep2_select_rep1_score")):
        x = quadratic(screen.a[:, k], screen.b[:, k])
        y = screen.double[:, k]
        beta = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
        r = y[test] - x[test] @ beta
        held = screen.double[test, 1 - k]
        result[key] = {}
        for pct in (5, 1):
            mask = abs(r) >= np.quantile(abs(r), 1 - pct / 100)
            result[key][f"top_{pct}pct"] = dict(
                n=mask.sum(), mlp=metrics(held[mask], mlp[mask]),
                selecting_replicate=metrics(held[mask], y[test][mask]))
    return result


@threadpool_limits.wrap(limits=1, user_api="blas")
def prediction(screen):
    a, b, y = screen.a[:, 2], screen.b[:, 2], screen.double[:, 2]
    x = features(a, b)
    output = {}
    for name, train, test in splits(screen):
        def fit(design):
            beta = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
            return design[test] @ beta

        scale = StandardScaler().fit(x[train])
        net = MLPRegressor(hidden_layer_sizes=(12,), activation="relu", batch_size=2048,
                           learning_rate_init=.01, early_stopping=True, n_iter_no_change=3,
                           tol=.0002, random_state=SEED)
        net.fit(scale.transform(x[train]), y[train])
        predictions = dict(additive=x[test, 0], linear=fit(np.c_[np.ones_like(y), x[:, :2]]),
                           quadratic=fit(quadratic(a, b)), mlp=net.predict(scale.transform(x[test])))
        target = y[test]
        r1, r2 = screen.double[test, :2].T
        size = abs(target - predictions["quadratic"])

        def score(mask):
            models = {key: metrics(target[mask], pred[mask]) for key, pred in predictions.items()}
            forward = metrics(r2[mask], r1[mask])
            reverse = metrics(r1[mask], r2[mask])
            ceiling = (forward["r2"] + reverse["r2"]) / 2
            noise = forward["rmse"] / 2
            mean_reference = 1 - noise**2 / np.var(target[mask])
            return dict(n=mask.sum(), models=models, rep1_to_rep2=forward, rep2_to_rep1=reverse,
                        replicate_r2=ceiling, replicate_rmse=forward["rmse"],
                        r2_gap_to_mlp=ceiling - models["mlp"]["r2"],
                        mean_noise_rmse=noise, mean_reliability_r2=mean_reference,
                        mean_reliability_gap_to_mlp=mean_reference - models["mlp"]["r2"])

        def gene_set(rows):
            return np.union1d(screen.i[rows], screen.j[rows])

        g1, g2 = gene_set(train), gene_set(test)
        q95, q99 = np.quantile(size, [.95, .99])
        output[name] = dict(
            n_train=len(train), n_test=len(test), n_omitted=len(y) - len(train) - len(test),
            train_genes=len(g1), test_genes=len(g2), shared_genes=len(np.intersect1d(g1, g2)),
            absolute_quadratic_cutoffs=[q95, q99], all=score(np.ones(len(test), dtype=bool)),
            top_5pct=score(size >= q95), top_1pct=score(size >= q99),
            replicate_selected_tails=replicate_selected_tails(screen, train, test, predictions["mlp"]),
        )
    return output


def matched_baselines(screen, residual, width=.025, min_pairs=50):
    """Use all pairs in each box, including discordant outcomes in the noise estimate."""
    a, b, y = screen.a, screen.b, screen.double
    boxes = np.floor(np.sort([a[:, 2], b[:, 2]], axis=0) / width).astype(int)
    order = np.lexsort(boxes)
    cuts = np.flatnonzero(np.any(np.diff(boxes[:, order]), axis=0)) + 1
    additive = y - a - b
    records, examples = [], []

    def example(i):
        return dict(A=screen.genes[screen.i[i]], B=screen.genes[screen.j[i]],
                    gamma_A=a[i], gamma_B=b[i], gamma_AB=y[i],
                    additive_residual=additive[i], quadratic_residual=residual[i])

    for ids in np.split(order, cuts):
        lower = boxes[:, ids[0]] * width
        if len(ids) < min_pairs or lower[0] + width > -.15:
            continue
        r1, r2, avg = y[ids].T
        high = np.quantile(np.minimum(r1, r2), .95)
        low = np.quantile(np.maximum(r1, r2), .05)
        spread = np.ptp(np.quantile(avg, [.05, .95]))
        noise = np.ptp(np.quantile(r1 - r2, [.05, .95]))
        plus = (residual[ids, :2] >= .05).all(axis=1)
        minus = (residual[ids, :2] <= -.05).all(axis=1)
        up_ids = ids[plus & (additive[ids, :2] >= .05).all(axis=1)]
        down_ids = ids[minus & (additive[ids, :2] <= -.05).all(axis=1)]
        records.append((len(ids), spread, high - low, noise, plus.any() and minus.any()))
        if len(up_ids) and len(down_ids):
            # For examples require the direction to survive both definitions of interaction.
            up = up_ids[residual[up_ids, :2].min(axis=1).argmax()]
            down = down_ids[residual[down_ids, :2].max(axis=1).argmin()]
            examples.append(dict(lower_bounds=lower, n=len(ids), spread=spread,
                                 concordant_spread=high - low, noise_spread=noise,
                                 n_buffered=len(up_ids), n_collapse=len(down_ids),
                                 buffered=example(up), collapse=example(down)))
    counts, spread, concordant, noise, opposite = np.asarray(records).T
    return dict(
        width=width, min_pairs=min_pairs, n_boxes=len(records), n_pairs=int(counts.sum()),
        median_spread=np.median(spread), median_concordant_spread=np.median(concordant),
        median_noise_spread=np.median(noise), boxes_wider_than_noise=(spread > noise).sum(),
        concordant_wider_than_noise=(concordant > noise).sum(),
        concordant_wider_than_half_noise=(concordant > noise / 2).sum(),
        boxes_with_opposite_residuals=int(opposite.sum()),
        boxes_opposite_under_both_models=len(examples),
        examples=sorted(examples, key=lambda r: -r["n"])[:2],
    )


@threadpool_limits.wrap(limits=1, user_api="blas")
def analyze(raw, screens):
    lines, residuals = {}, {}
    for host, screen in screens.items():
        distribution, r = interactions(screen)
        residuals[host] = r
        lines[host] = dict(coverage=screen.coverage, distributions=distribution,
                           rescue=rescue(screen), prediction=prediction(screen),
                           matched_baselines=matched_baselines(screen, r))
    return {
        "source": dict(accession="GSE116198", file=FILE, url=URL, readout="sgRNA Sequencing",
                       reference="Horlbeck et al. Mapping the Genetic Landscape of Human Cells. "
                                 "Cell (2018). PMID 30033366. DOI 10.1016/j.cell.2018.06.010.",
                       channels=CHANNELS, **raw),
        "method": {
            "aggregation": "Require all three channels per guide pair within each line. Pool both "
                           "orientations with equal weight per row. Subtract the channel-specific "
                           "median negative++negative from single and double means. Use one negative "
                           "for singles and distinct genes with single estimates for doubles. "
                           "Triples follow source channel order. Rescue arrays use replicates 1 and 2.",
            "distributions": "Fitness loss is max(0, -gamma) on the supplied average. Additive "
                             "delta = AB - (A + B). Quadratic residual = AB - f(A,B) with OLS "
                             "on [1, A+B, (A+B)^2, A*B], separately per channel over all pairs. "
                             "Compare absolute average-channel residuals to absolute R1-R2 of both "
                             "the phenotype and the corresponding replicate-specific residuals.",
            "rescue": "Both B replicates <= -0.15 and both AB-A gains >= threshold. Rank examples "
                      "by smaller gain. Compare with one-replicate calls and q95 of absolute "
                      "gain disagreement across eligible directions. noise_spans_reversal counts "
                      "eligible directions where that disagreement spans the distance from the "
                      "less harmful B replicate to the threshold. These controls do not estimate FDR.",
            "host_context": "Match unordered pairs by gene symbols. Compare mean-channel quadratic "
                            "residuals. Strong requires the same sign and at least the threshold "
                            "magnitude in each replicate within a line. For strong_in_both count "
                            "only reversals in both replicates. Other sign counts use mean channels.",
            "prediction": "Hold out 20% of unordered pairs, or 30% of genes retaining only edges "
                          "internal to each partition. Fit on training pairs only. Predict mean AB "
                          "from mean singles using sum, linear OLS on sum and absolute difference, "
                          "quadratic OLS or a 12-unit ReLU MLP on standardized sum, absolute "
                          "difference, product, min and max. Tail sets use absolute test residuals "
                          "from training-only quadratic OLS and are selected on observed outcomes. "
                          "Sensitivity selects tails on one replicate using its own training fit "
                          "and scores against the other replicate. MLP inputs remain mean singles.",
            "seed": SEED,
            "noise": "Replicate R2 averages both directional R2 scores. Gap = reference minus MLP. "
                     "A single noisy replicate predicting the other is no hard ceiling for a mean. "
                     "Under independent centered errors the half-difference estimates noise scale "
                     "in the two-replicate mean. Mean reliability R2 = 1 - (replicate RMSE / 2)^2 "
                     "/ variance of target. Shared bias and tail selection can invalidate this model.",
            "matched_baselines": "Bin sorted mean singles on a fixed zero-anchored grid with the "
                                 "more harmful bin ending at or below -0.15. Report unweighted box "
                                 "medians of q95-q05 of mean AB and signed R1-R2. Concordant spread "
                                 "uses q95(min(R1,R2)) - q05(max(R1,R2)) to require separation in "
                                 "both replicates. Opposite requires both quadratic residuals >= 0.05 "
                                 "for one pair and <= -0.05 for another. Examples and their counts "
                                 "also require the same thresholds on additive residuals. Show the "
                                 "largest such boxes, ranking pairs by the weaker quadratic residual.",
        },
        "cell_lines": lines, "host_context": host_context(screens, residuals),
        "scope": [
            "Only k <= 2 versus toy k <= 10. Continuous CRISPRi knockdown differs from binary deletion.",
            "Immortalized K562 and Jurkat lines cannot establish tumor behavior or a causal host switch.",
            "Gene-level means over sgRNAs hide guide heterogeneity. Replicates can share systematic "
            "errors and pairs share genes. Replicate differences include all unshared variation.",
            "Residuals can reflect omitted curvature, guide effects or measurement error. Nearby "
            "baselines are not identical inputs. A performance gap does not establish an irreducible "
            "bound, resource limitation or history dependence.",
        ],
    }


def run(data_dir=ROOT / "data_cache", download=False):
    return analyze(*aggregate(cached_file(data_dir, download)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_cache")
    parser.add_argument("--download", action="store_true", help="Fetch missing input from GEO")
    args = parser.parse_args()
    save_result("exp1_gi_confrontation", run(args.data_dir, args.download))
