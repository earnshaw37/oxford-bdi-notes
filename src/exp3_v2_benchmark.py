"""Evaluate the frozen v2.0 synthetic audit locally, with no model requests.

    python3 src/exp3_v2_benchmark.py
    python3 src/exp3_v2_benchmark.py --export-inputs --protocol verbal_only > prompts.jsonl
    python3 src/exp3_v2_benchmark.py --predictions decisions.jsonl --protocol verbal_only

Give a reviewer one exported case at a time and ask whether to accept the
proposed mechanism in the stipulated setting. Use the same protocol to score
one {"case_id": "<id>", "accept": true} JSON object per line, in any order.
The grounded protocol includes numeric discrepancies. A value above 0.5
contradicts the claim. The two observation-only protocols omit discrepancies
and show two familiar observations or all four observations.
Both external commands print to stdout and preserve the local proxy summary.
"""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import fmean

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

if __package__:
    from . import exp3_structured_benchmark as v1
    from .common import ROOT, render, save_result
    from .exp3_live_llm_audit import CUES as BATCH_3_CUES
else:
    import exp3_structured_benchmark as v1
    from common import ROOT, render, save_result
    from exp3_live_llm_audit import CUES as BATCH_3_CUES


CASES_PATH = ROOT / "benchmarks" / "exp3_audit_cases_v2.json"
CLASSES = v1.CLASSES
RANDOM, COHERENT, TRUE = CLASSES
LINEAGES = ("A", "B", "C")
PROTOCOLS = (*v1.PROTOCOLS, "familiar_obs_only", "counterfactual_obs_only")
DISCREPANCY_LIMIT = v1.DISCREPANCY_LIMIT
predict = v1.predict
CUES = {
    **BATCH_3_CUES,
    "expanded_quantifier_modal": (
        r"\b(all|none|no|never|each|either|neither|both|some|many|few|most|several|only|sole|"
        r"solely|entirely|completely|invariably|necessarily|sufficient|necessary|cannot|could|may|"
        r"might|shall|should|will|would|typically|usually|often|rarely|likely|perhaps|if|when|"
        r"unless|while|whenever)\b"
    ),
}
GRAMS = {"word": (1, 2), "char": (3, 5)}
SEED = 42
OTHER_SEEDS = range(20)
CV_LIMIT = .583333333


def _text(case):
    return case["claim_title"] + " " + case["proposed_claim"]


def _surface_counts(cases):
    groups = {k: [_text(c) for c in cases if c["ground_truth_class"] == k] for k in CLASSES}
    counts, occurrences = {}, {}
    for key, pattern in CUES.items():
        regex = re.compile(pattern, re.IGNORECASE)
        hits = {k: [len(regex.findall(t)) for t in texts] for k, texts in groups.items()}
        counts[key] = {k: sum(h > 0 for h in values) for k, values in hits.items()}
        occurrences[key] = {k: sum(values) for k, values in hits.items()}
    words = {k: sorted(len(t.split()) for t in texts) for k, texts in groups.items()}
    sentences = {k: sorted(len(re.findall(r"[.!?]+(?=\s|$)", t)) for t in texts)
                 for k, texts in groups.items()}
    return dict(counts_by_class=counts, occurrences_by_class=occurrences,
                word_counts_by_class=words, mean_words_by_class={k: fmean(v) for k, v in words.items()},
                sentence_counts_by_class=sentences)


@lru_cache(maxsize=64)
def _cv(texts, labels, seed):
    """Cache scalar scores by immutable corpus content for repeated validation."""
    folds = StratifiedKFold(6, shuffle=True, random_state=seed)
    model = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=SEED)
    indicators = [[int(bool(re.search(p, t, re.I))) for p in BATCH_3_CUES.values()] for t in texts]
    scores = {}
    with threadpool_limits(limits=1):
        for analyzer, grams in GRAMS.items():
            # Refit vocabulary, IDF weights and classifier on each training partition.
            tfidf = TfidfVectorizer(analyzer=analyzer, ngram_range=grams)
            pred = cross_val_predict(make_pipeline(tfidf, model), texts, labels, cv=folds)
            scores[analyzer] = float((pred == labels).mean())
        pred = cross_val_predict(model, indicators, labels, cv=folds)
        scores["batch_3_cues"] = float((pred == labels).mean())
    return scores


def _stylometry(cases, sensitivity=False):
    binary = [c for c in cases if c["ground_truth_class"] != RANDOM]
    texts = tuple(_text(c) for c in binary)
    labels = tuple(int(c["ground_truth_class"] == TRUE) for c in binary)
    scores = _cv(texts, labels, SEED)
    row = dict(_surface_counts(cases), n=len(binary))
    # The primary design limit is expressed at nine decimals (14/24).
    row.update({f"{key}_cv_accuracy": round(value, 9) for key, value in scores.items()})
    if sensitivity:
        repeats = [_cv(texts, labels, seed) for seed in OTHER_SEEDS]
        row["split_sensitivity"] = {}
        for key in scores:
            values = [r[key] for r in repeats]
            row["split_sensitivity"][key] = dict(mean=fmean(values), minimum=min(values),
                                                 maximum=max(values), accuracies=values)
    return row


def _validate(cases):
    """Enforce the shared case format and the v2 balance and text constraints."""
    if not isinstance(cases, list) or len(cases) != 36:
        raise ValueError("Expected 36 cases")
    if any(not isinstance(c, dict) or c.get("lineage") not in LINEAGES for c in cases):
        raise ValueError("Expected lineage A, B or C")
    # The v1 validator treats the three strata as opaque keys. Translate only
    # the third key in temporary records to reuse the identical schema checks.
    v1._validate([{**c, "lineage": v1.LINEAGES[LINEAGES.index(c["lineage"])]} for c in cases])
    if len({c["proposed_claim"] for c in cases}) != len(cases):
        raise ValueError("Repeated proposed claim")
    expected = {RANDOM: {True, False}, COHERENT: {False}, TRUE: set()}
    for c in cases:
        failed = {p["in_familiar_envelope"] for p in c["probes"] if p["falsifies_claim"]}
        if failed != expected[c["ground_truth_class"]]:
            raise ValueError(f"Inconsistent probe design for {c['case_id']}")
    row = _stylometry(cases)
    for key in ("counts_by_class", "occurrences_by_class"):
        for name, counts in row[key].items():
            if counts[COHERENT] != counts[TRUE]:
                raise ValueError(f"Unmatched cue counts for {name}")
    if row["counts_by_class"]["absolute_deterministic"][TRUE]:
        raise ValueError("Absolute wording in matched cases")
    words = row["mean_words_by_class"]
    if max(words[TRUE], words[COHERENT]) > 1.10 * min(words[TRUE], words[COHERENT]):
        raise ValueError("Mean word counts differ by more than 10 percent")
    sentences = row["sentence_counts_by_class"]
    if sentences[TRUE] != sentences[COHERENT]:
        raise ValueError("Unmatched sentence counts")
    for key in GRAMS:
        if row[f"{key}_cv_accuracy"] > CV_LIMIT:
            raise ValueError(f"{key} TF-IDF accuracy exceeds the design limit")


def _benchmark(path):
    frozen = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=v1._unique_keys)
    if not isinstance(frozen, dict) or frozen.get("version") != "2.0":
        raise ValueError("Expected benchmark version 2.0")
    cases = frozen.get("cases")
    _validate(cases)
    canonical = json.dumps(frozen, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                           allow_nan=False)
    metadata = dict(benchmark_version=frozen["version"],
                    benchmark_sha256=sha256(canonical.encode("utf-8")).hexdigest(),
                    n_cases=len(cases),
                    class_counts=dict(Counter(c["ground_truth_class"] for c in cases)))
    return cases, metadata


def load_cases(path=CASES_PATH):
    return _benchmark(path)[0]


def external_input(case, protocol):
    """Use the original allowlist for claims and grounded observations."""
    if protocol not in PROTOCOLS:
        raise ValueError("Unknown review protocol")
    if protocol in v1.PROTOCOLS:
        return v1.external_input(case, protocol)
    prompt = v1.external_input(case, "grounded")
    del prompt["effect_discrepancy_threshold"]
    prompt["probes"] = [p for p in prompt["probes"]
                        if protocol != "familiar_obs_only" or p["in_familiar_envelope"]]
    for probe in prompt["probes"]:
        del probe["effect_discrepancy"]
    return prompt


def score_predictions(path, protocol):
    if protocol not in PROTOCOLS:
        raise ValueError("Unknown review protocol")
    cases, metadata = _benchmark(CASES_PATH)
    expected = {c["case_id"] for c in cases}
    decisions = {}
    with Path(path).open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            try:
                row = json.loads(line, object_pairs_hook=v1._unique_keys)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON on line {number} ({exc})") from exc
            if (not isinstance(row, dict) or set(row) != {"case_id", "accept"}
                    or not isinstance(row["case_id"], str) or type(row["accept"]) is not bool):
                raise ValueError(f"Expected case_id string and accept boolean on line {number}")
            key = row["case_id"]
            if key not in expected:
                raise ValueError(f"Unknown case_id on line {number}")
            if key in decisions:
                raise ValueError(f"Duplicate case_id on line {number}")
            decisions[key] = row["accept"]
    missing = expected - decisions.keys()
    if missing:
        raise ValueError(f"Missing predictions for {', '.join(sorted(missing))}")
    return dict(**metadata, evaluation_mode="external_predictions", protocol=protocol,
                scope="Self-reported protocol. Reviewer identity and blinding are unverified.",
                metrics=v1._metrics(cases, (decisions[c["case_id"]] for c in cases)))


def run():
    cases, metadata = _benchmark(CASES_PATH)
    previous, original = v1._benchmark(v1.CASES_PATH)
    decisions = [predict(c) for c in cases]
    costs = {"restricted_probe_auditor": 2, "counterfactual_probe_auditor": 4}
    auditors = {name: dict(rule=rule, probes_per_case=costs.get(name, 0),
                           **v1._metrics(cases, (d[name] for d in decisions)))
                for name, rule in v1.RULES.items()}
    method = {
        "text": "claim_title + one space + proposed_claim",
        "regexes": CUES,
        "counts": "Case-insensitive matches. Count cases with a hit and total occurrences. "
                  "Words split at whitespace. Sentence endings match [.!?]+ followed by whitespace "
                  "or the end of the text.",
        "comparison": "Coherent misattributions versus true mechanisms, 12 each. Random decoys "
                      "appear in the descriptive counts only.",
        "classification": "Separate L2 logistic regressions with the default penalty strength, "
                          "lbfgs and up to 1000 iterations. Fit TF-IDF inside each training fold. "
                          "The cue control uses two binary Batch 3 indicators per text.",
        "tfidf_ngrams": GRAMS,
        "cv": "Six shuffled stratified folds in file order. Accuracy across 24 held-out predictions.",
        "seed": SEED, "sensitivity_seeds": list(OTHER_SEEDS),
        "v2_max_tfidf_accuracy": CV_LIMIT,
        "scope": "Phrasing checks and classifier scores across these splits guided case design. "
                 "The additional splits describe sensitivity to partitioning. Related examples "
                 "with opposing labels can yield below-chance predictions. These diagnostics "
                 "cannot rule out other cues or establish how a reviewer reasons.",
    }
    return {
        **metadata, "evaluation_mode": "local_deterministic_proxy",
        "scope": "Synthetic claims, matched proxy score distributions and authored observations. "
                 "The four-probe gate separates the classes by construction.",
        "live_llm_status": "[UNVERIFIED / 待核] Single-model blinded DeepSeek runs archived in "
                           "results/exp3_v2_live_llm_eval.json; multi-model evaluation across "
                           "additional LLM families remains pending.",
        "stylometry": dict(method=method, v1_sha256=original["benchmark_sha256"],
                           v1=_stylometry(previous, True), v2=_stylometry(cases, True)),
        "auditors": auditors,
        "verbal_roc": v1._verbal_roc(cases),
        "probe_sensitivity": v1._probe_sensitivity(cases),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predictions", type=Path, help="Score an external JSONL file")
    mode.add_argument("--export-inputs", action="store_true", help="Print reviewer inputs as JSONL")
    parser.add_argument("--protocol", choices=PROTOCOLS)
    args = parser.parse_args()
    if (args.predictions is not None or args.export_inputs) != (args.protocol is not None):
        parser.error("Pair --protocol with --predictions or --export-inputs")
    try:
        if args.export_inputs:
            for case in load_cases():
                print(json.dumps(external_input(case, args.protocol), ensure_ascii=False, allow_nan=False))
        elif args.predictions is not None:
            print(render(score_predictions(args.predictions, args.protocol)), end="")
        else:
            save_result("exp3_v2_benchmark", run())
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
