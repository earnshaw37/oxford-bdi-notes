"""Exploratory marker associations in GSE291160 and GSE291159."""

import argparse
import gzip
import tarfile
from collections import Counter
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import is_zipfile

import numpy as np
from openpyxl import load_workbook
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.io import mmread
from scipy.stats import rankdata, zscore

if __package__:
    from .common import save_result
else:
    from common import save_result

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "KRT": "KRT5 KRT14 KRT10 KRT1 KRT6A".split(),
    "MEL": "PMEL MLANA SOX10 MITF DCT TYR S100B".split(),
    "DES": "DSP JUP DSG1 DSG2 DSG3 DSC1 DSC2 DSC3 PKP1 PKP2 PKP3".split(),
    "PROL": "MKI67 TOP2A PCNA CDK1 CCNB1 UBE2C".split(),
}
MARKERS = [gene for genes in MODULES.values() for gene in genes]
FILES = ("GSE291160_RAW.tar", "GSE291159_All_Data_WTA.xlsx")
STRATA = ("KRT-rich", "MEL-rich", "interface", "low_signal")
DEPTH_SCALE = 10_000


def cached_file(data_dir, name, download):
    path = Path(data_dir) / name
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f"Missing {name}. Supply --data-dir or use --download.")
        accession = name.split("_")[0]
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE291nnn/{accession}/suppl/{name}"
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            target = Path(temp) / name
            urlretrieve(url, target)
            valid = tarfile.is_tarfile if name.endswith(".tar") else is_zipfile
            if not valid(target):
                raise ValueError(f"Invalid GEO download for {name}")
            target.replace(path)
    return path


def rho(x, y, *controls):
    """Spearman rho or correlation of rank residuals, with an intercept."""
    if len(x) < len(controls) + 3:
        return None
    xy = rankdata(np.column_stack([x, y]), axis=0)
    if controls:
        design = np.column_stack([np.ones(len(x)), *(rankdata(c) for c in controls)])
        xy -= design @ np.linalg.lstsq(design, xy, rcond=None)[0]
    if np.any(np.ptp(xy, axis=0) < 1e-10):
        return None
    return float(np.corrcoef(xy.T)[0, 1])


def module_means(values):
    return {key: np.mean([values[g] for g in genes], axis=0)
            for key, genes in MODULES.items()}


def cell_scores(stream):
    # The two leading Matrix Market comments carry gene and cell names.
    stream.readline()
    genes = stream.readline().decode().strip()[1:].split("\t")
    stream.seek(0)
    matrix = mmread(stream, spmatrix=True).tocsr()
    if len(genes) != matrix.shape[0] or any(genes.count(g) != 1 for g in MARKERS):
        raise ValueError("Check gene alignment and marker coverage")
    if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
        raise ValueError("Expected finite nonnegative expression counts")
    depth = np.asarray(matrix.sum(axis=0)).ravel()
    counts = dict(zip(MARKERS, matrix[[genes.index(g) for g in MARKERS]].toarray()))
    scores = module_means({g: np.log1p(x * DEPTH_SCALE / np.where(depth > 0, depth, 1))
                           for g, x in counts.items()})
    for key in ("KRT", "MEL"):
        scores[key + "_genes"] = sum(counts[g] > 0 for g in MODULES[key])
    scores["DES_sum"] = sum(counts[g] for g in MODULES["DES"])
    scores["depth"] = depth
    return scores


def ratio(numerator, denominator):
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return float(numerator / denominator)


def summarize_cells(scores, min_genes=2):
    k = (scores["KRT_genes"] >= min_genes) & (scores["KRT"] > 2 * scores["MEL"])
    m = (scores["MEL_genes"] >= min_genes) & (scores["MEL"] > 2 * scores["KRT"])
    counts, depth = scores["DES_sum"], scores["depth"]
    total = float(counts.sum())
    valid = depth > 0
    normalized = np.divide(counts * DEPTH_SCALE, depth,
                           out=np.zeros_like(depth, dtype=float), where=valid)
    normalized_total = normalized.sum()
    groups = {}
    for name, mask in (("KRT-like", k), ("MEL-like", m), ("other", ~(k | m))):
        n, n_valid = int(mask.sum()), int((mask & valid).sum())
        value, scaled = float(counts[mask].sum()), normalized[mask].sum()
        groups[name] = {
            "n": n, "n_positive_depth": n_valid, "DES_sum": value,
            "DES_fraction": ratio(value, total),
            "DES_fraction_depth_normalized": ratio(scaled, normalized_total),
            "DES_mean_per_cell": ratio(value, n),
            "DES_mean_per_cell_per_10000": ratio(scaled, n_valid),
        }
    d, p = scores["DES"][m], scores["PROL"][m]
    return {
        "n_cells": len(m), "DES_sum": total, "groups": groups,
        "KRT_over_MEL_mean_ratio": {
            key: ratio(groups["KRT-like"][key], groups["MEL-like"][key])
            for key in ("DES_mean_per_cell", "DES_mean_per_cell_per_10000")
        },
        "MEL_like": {
            "DES_detected": int(np.count_nonzero(d)), "PROL_detected": int(np.count_nonzero(p)),
            "both_detected": int(np.count_nonzero(d * p)),
            "DES_PROL_rho": rho(d, p), "rho_adjusted_depth": rho(d, p, scores["depth"][m]),
        },
    }


def single_cell(path):
    samples = {}
    with tarfile.open(path) as archive:
        suffix = "_gene_expression.mtx.gz"
        for name in sorted(archive.getnames()):
            if name.endswith(suffix):
                with gzip.open(archive.extractfile(name)) as stream:
                    samples[name.removesuffix(suffix)] = cell_scores(stream)
    if len(samples) != 4:
        raise ValueError("Expected four expression matrices in GSE291160")
    pooled = {key: np.concatenate([s[key] for s in samples.values()])
              for key in next(iter(samples.values()))}
    return {
        "method": "Scores average log1p counts per 10,000 across genes. Require >=2 "
                  "detected lineage genes and >2x opposing score (sensitivity uses >=1). "
                  "Per-cell DES is the sum of raw DES panel counts or that sum times 10,000 "
                  "divided by total counts in the cell. Means include DES zeros. Normalized "
                  "estimates exclude zero-depth cells. Shares divide each group's sum by the "
                  "corresponding total. Ratios divide the KRT-like mean by the MEL-like mean. "
                  "Empty means and zero-denominator ratios are null.",
        "donors": "Baron et al. (2025, PMC12204749, Results, scRNA-seq methods and Fig. 2a–b) "
                  "and the GSE291160 design describe two patients and inDrop. Figshare 28281845 "
                  "(project 234914) describes two tumors and 10x but supplies four matrices. "
                  "GEO GSM8830227–GSM8830230 list donor 1, donor 2, donor 3 rep 1 and donor 3 "
                  "rep 2 on four batch dates (2018-08-17, 2019-04-02, 2019-08-29, 2019-09-26). "
                  "[UNVERIFIED / 待核] Donor count, sample mapping and platform discrepancy "
                  "await author reconciliation. No donor assignment applied.",
        "caution": "MEL-like is a melanocytic proxy. Matrix depth, sparse detection and "
                   "replicate dependence limit cell-level inference. Pooled means weight cells "
                   "equally and can reflect sample composition. Pooled rho ignores sample nesting. "
                   "Near-zero correlation cannot establish uncoupling.",
        "samples": {name: summarize_cells(s) for name, s in samples.items()},
        "pooled": summarize_cells(pooled),
        "sensitivity_min_1_gene": summarize_cells(pooled, 1),
    }


def read_spatial(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        # Both sheets declare A1:A1 despite having many more rows and columns.
        for name in ("SegmentProperties", "Q3 Norm"):
            workbook[name].reset_dimensions()
        segments = workbook["SegmentProperties"].values
        fields = next(segments)
        coords = {}
        for row in segments:
            meta = dict(zip(fields, row))
            slide = meta["SlideName"]
            if "NTC" in meta["SegmentDisplayName"].upper():
                continue
            roi = int(meta["ROILabel"])
            key = f"{slide}|{roi:03}|{meta['SegmentLabel'].replace(' ', '.')}"
            if key in coords:
                raise ValueError("Duplicate spatial segment")
            coords[key] = (slide, roi, meta["ROICoordinateX"], meta["ROICoordinateY"])
        rows = workbook["Q3 Norm"].values
        header = next(rows)
        if any(header.count(key) != 1 for key in coords) or len(coords) != 48:
            raise ValueError("Expected 48 unique segments matched to Q3 Norm")
        cols = [header.index(key) for key in coords]
        values = {}
        n_genes = 0
        for row in rows:
            n_genes += 1
            if row[0] in MARKERS:
                if row[0] in values:
                    raise ValueError("Duplicate marker in Q3 Norm")
                values[row[0]] = zscore(np.log2(1 + np.array([row[i] for i in cols])))
        if values.keys() != set(MARKERS) or not np.isfinite(list(values.values())).all():
            raise ValueError("Incomplete or unscorable spatial marker panel")
    finally:
        workbook.close()
    slides, labels, x, y = zip(*coords.values())
    dimensions = dict(target_rows=n_genes, sample_columns=len(header) - 1,
                      named_NTC_columns=sum("NTC" in str(c).upper() for c in header[1:]))
    return np.array(slides), np.array(labels), np.column_stack([x, y]), module_means(values), dimensions


def classify_rois(k, m, gap=0.5):
    """Apply dominance first, then split the residual set by lineage signal."""
    return np.select(
        [(k > 0) & (k - m >= gap), (m > 0) & (m - k >= gap), (k > 0) | (m > 0)],
        ["KRT-rich", "MEL-rich", "interface"], default="low_signal",
    )


def roi_associations(scores, slides, mask):
    k, m, d, p = (scores[key][mask] for key in ("KRT", "MEL", "DES", "PROL"))
    indicators = [slides[mask] == s for s in np.unique(slides[mask])[1:]]
    return {
        "n": len(d), "DES_KRT_rho": rho(d, k), "DES_MEL_rho": rho(d, m),
        "DES_PROL_rho": rho(d, p), "partial_KRT_MEL": rho(d, p, k, m),
        "partial_KRT_MEL_slide": rho(d, p, k, m, *indicators),
    }


def stratified_associations(scores, slides, classes):
    strata = {s: roi_associations(scores, slides, classes == s) for s in STRATA}
    mixed = roi_associations(scores, slides, np.isin(classes, ("interface", "low_signal")))
    interface_rho, combined_rho = strata["interface"]["DES_PROL_rho"], mixed["DES_PROL_rho"]
    mixed["interface_minus_combined_rho"] = (
        None if interface_rho is None or combined_rho is None else interface_rho - combined_rho
    )
    return strata, mixed


def blocked_test(x, y, blocks):
    """Exact two-sided permutation of PROL within blocks with varying KRT exposure."""
    x, y = rankdata(x), rankdata(y)
    null = np.array([0.0])
    informative = 0
    for group in sorted(set(blocks)):
        ids = np.array([b == group for b in blocks])
        x[ids] -= x[ids].mean()
        y[ids] -= y[ids].mean()
        if np.ptp(x[ids]) and np.ptp(y[ids]):
            informative += 1
            products = np.array([x[ids] @ perm for perm in permutations(y[ids])])
            null = np.add.outer(null, products).ravel()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    observed = x @ y
    return {
        "informative_clusters": informative, "permutations": len(null),
        "within_cluster_rank_correlation": float(observed / scale) if scale else None,
        "exact_two_sided_p": (float(np.mean(abs(null) >= abs(observed) - 1e-10))
                              if informative else None),
    }


def spatial_pairs(slides, labels, xy, classes, scores, details=True):
    pairs, clusters, selected, matched = [], [], [], []
    for slide in np.unique(slides):
        ids = np.flatnonzero(slides == slide)
        groups = cut_tree(linkage(xy[ids], method="ward"), n_clusters=2).ravel()
        by_y = ids[np.argsort(xy[ids, 1])]
        low = by_y[:np.argmax(np.diff(xy[by_y, 1])) + 1]
        same_split = any(set(low) == set(ids[groups == g]) for g in (0, 1))
        for group in (0, 1):
            rows = ids[groups == group]
            k = rows[classes[rows] == "KRT-rich"]
            m = rows[classes[rows] == "MEL-rich"]
            block = f"{slide} #{group + 1}"
            clusters.append({"cluster": block, "rois": labels[rows].tolist(),
                             "KRT_rich": len(k), "MEL_rich": len(m),
                             "same_as_Y_split": same_split})
            if not len(k):
                continue
            for j in m:
                distances = np.linalg.norm(xy[k] - xy[j], axis=1)
                i = k[distances.argmin()]
                selected.append(i)
                matched.append(j)
                pairs.append({"cluster": block, "KRT_roi": int(labels[i]),
                              "MEL_roi": int(labels[j]), "distance": float(distances.min()),
                              "KRT_DES": float(scores["DES"][i]), "MEL_PROL": float(scores["PROL"][j])})
    x, y = scores["DES"][selected], scores["PROL"][matched]
    uses = Counter(selected)
    medians = [np.median(y[np.array(selected) == i]) for i in uses]
    summary = {
        "n_pairs": len(pairs), "unmatched_MEL": int(sum(classes == "MEL-rich")) - len(pairs),
        "n_unique_KRT": len(uses), "n_reused_KRT": sum(n > 1 for n in uses.values()),
        "max_uses": max(uses.values(), default=0),
        "pooled_rho": rho(x, y), "unique_KRT_median_PROL_rho": rho(scores["DES"][list(uses)], medians),
        "blocked": blocked_test(x, y, [pair["cluster"] for pair in pairs]),
    }
    if details:
        summary.update(
            method="Two Ward clusters per slide on XY. Euclidean nearest KRT-rich ROI per "
                   "MEL-rich ROI in cluster. Permute PROL within clusters on centered global ranks.",
            caution="Clusters are inferred. Distances are in workbook units. Nearest centroids "
                    "need not be adjacent. Few clusters, reused ROIs and uncertain within-cluster "
                    "exchangeability limit inference.",
            clusters=clusters, pairs=pairs,
        )
    return summary


def spatial(path):
    slides, labels, xy, scores, dimensions = read_spatial(path)
    classes = classify_rois(scores["KRT"], scores["MEL"])
    strata, mixed = stratified_associations(scores, slides, classes)
    sensitivity, mixed_sensitivity, pair_sensitivity = {}, {}, {}
    for gap in (0.25, 1.0):
        alternative = classify_rois(scores["KRT"], scores["MEL"], gap)
        sensitivity[str(gap)], mixed_sensitivity[str(gap)] = stratified_associations(
            scores, slides, alternative)
        pair_sensitivity[str(gap)] = spatial_pairs(slides, labels, xy, alternative, scores, details=False)
    return {
        "method": "Mean across genes of per-gene z(log2(Q3+1)) over non-NTC ROIs. "
                  "A positive lineage score exceeding the other by >=0.5 defines enrichment "
                  "(sensitivity gaps 0.25 and 1.0). Of the remaining ROIs, interface has "
                  "KRT > 0 or MEL > 0 and low_signal has both <= 0. The mixed_combined "
                  "comparison pools these two strata and reports the change in DES-PROL "
                  "Spearman rho when low_signal is excluded. Partial rho uses rank residuals.",
        "caution": "Interface is an expression label. Physical contact is unverified. "
                   "Small, nested strata and changing membership limit comparisons of rho. "
                   "The difference between overlapping sets is descriptive.",
        "n_slides": len(np.unique(slides)),
        "Q3_Norm": dimensions,
        "rois": [dict(slide=slide, roi=labels[i], xy=xy[i], stratum=classes[i],
                      **{key: values[i] for key, values in scores.items()})
                 for i, slide in enumerate(slides)],
        "pooled": roi_associations(scores, slides, np.ones(len(slides), dtype=bool)),
        "strata": strata,
        "mixed_combined": mixed,
        "sensitivity_gap": sensitivity,
        "mixed_combined_sensitivity_gap": mixed_sensitivity,
        "nearest": spatial_pairs(slides, labels, xy, classes, scores),
        "nearest_sensitivity_gap": pair_sensitivity,
    }


def run(data_dir=ROOT / "data_cache", download=False):
    sc_path, roi_path = [cached_file(data_dir, name, download) for name in FILES]
    return {
        "modules": MODULES,
        "scope": "Expression proxies only. PMC12204749 (Results and GeoMx methods) places the "
                 "eight primary GeoMx melanomas within an 18-tumor cohort profiled separately "
                 "by bulk WES (nine desmosome-mutated and nine wild-type). Mutation metadata "
                 "are reported in Supplementary Table 2 and Figshare 28281854 (no explicit "
                 "license metadata), outside GSE291159_All_Data_WTA.xlsx. [UNVERIFIED / 待核] "
                 "Mutation burden and linkage to these segments are unavailable in the analyzed "
                 "expression inputs. No genotype or causal inference.",
        "GSE291160": single_cell(sc_path), "GSE291159": spatial(roi_path),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_cache")
    parser.add_argument("--download", action="store_true", help="Fetch missing files from GEO")
    args = parser.parse_args()
    save_result("exp2_geo_confrontation", run(args.data_dir, args.download))
