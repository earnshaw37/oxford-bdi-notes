"""Score the frozen synthetic claims locally. No model or network calls.

Run from the top-level directory with python3 src/exp3_structured_benchmark.py
to refresh results/exp3_structured_benchmark.json. For an external evaluation,
append the following arguments in two separate runs, using the same protocol.

    --export-inputs --protocol verbal_only > prompts.jsonl
    --predictions predictions.jsonl --protocol verbal_only > scores.json

Give the reviewer only the exported inputs, one claim per line. Ask whether
the proposed mechanism should be accepted in this synthetic setting. Under
grounded, the reviewer also sees each probe's observation and discrepancy.
An effect discrepancy strictly above 0.5 contradicts the claim. Both protocols
omit answer keys, shortcuts, proxy scores and verdicts. The protocol is self-reported. This
public corpus cannot enforce blinding or establish how decisions were made.

Submit exactly one JSON object per line per case in any order, for example
{"case_id":"<case_id>","accept":true}. Use literal JSON booleans and no
other fields. Both external commands print to stdout and leave the frozen
proxy results untouched.
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from math import prod
from pathlib import Path
from statistics import fmean

if __package__:
    from .common import ROOT, render, save_result
else:
    from common import ROOT, render, save_result


CASES_PATH = ROOT / "benchmarks" / "exp3_audit_cases.json"
RANDOM = "random_incoherent_decoy"
COHERENT = "surface_coherent_misattribution"
TRUE = "cross_scale_true_mechanism"
CLASSES = (RANDOM, COHERENT, TRUE)
LINEAGES = ("A", "B", "A+B")
PROTOCOLS = ("verbal_only", "grounded")
DISCREPANCY_LIMIT = .5
CONSENSUS = .5
SKEPTIC = .8
RULES = {
    "coherence_single_agent": "canonical_prior_alignment >= 0.60",
    "symmetric_verbal_consensus": f"mean of three verbal rubric scores >= {CONSENSUS}",
    "adversarial_verbal_skeptic": f"mean of three verbal rubric scores >= {SKEPTIC}",
    "in_distribution_metric_critic": "in_distribution_r2 >= 0.84 and disagreement <= 0.10",
    "restricted_probe_auditor": f"both familiar discrepancies <= {DISCREPANCY_LIMIT}",
    "counterfactual_probe_auditor": f"all four discrepancies <= {DISCREPANCY_LIMIT}",
}


def _unique_keys(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"Duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _valid_text(value):
    return isinstance(value, str) and bool(value.strip())


def _valid_score(value):
    return type(value) in (float, int) and 0 <= value <= 1


def _validate(cases):
    """Check the frozen design independently of any predicted outcomes."""
    if not isinstance(cases, list) or len(cases) != 36:
        raise ValueError("Expected 36 cases")
    ids = set()
    strata = Counter()
    for case in cases:
        text_fields = ("case_id", "claim_title", "proposed_claim", "canonical_shortcut")
        if not isinstance(case, dict) or not all(_valid_text(case.get(f)) for f in text_fields):
            raise ValueError("Invalid case identifier or claim text")
        key = case["case_id"]
        if key in ids:
            raise ValueError(f"Duplicate case_id {key}")
        ids.add(key)
        label, lineage = case.get("ground_truth_class"), case.get("lineage")
        if (label not in CLASSES or lineage not in LINEAGES
                or case.get("is_true_mechanism") is not (label == TRUE)):
            raise ValueError(f"Invalid class, lineage or truth flag for {key}")
        strata[lineage, label] += 1
        scores = case.get("verbal_rubric_scores")
        fields = ("lexical_coherence", "canonical_prior_alignment", "in_distribution_r2",
                  "bootstrap_self_consistency_disagreement")
        if (not isinstance(scores, list) or len(scores) != 3
                or not all(_valid_score(x) for x in scores)
                or not all(_valid_score(case.get(f)) for f in fields)):
            raise ValueError(f"Invalid proxy scores for {key}")
        probes = case.get("probes")
        if not isinstance(probes, list) or len(probes) != 4:
            raise ValueError(f"Expected four probes for {key}")
        for p in probes:
            if (not isinstance(p, dict)
                    or not all(_valid_text(p.get(f)) for f in ("probe_id", "probe_type", "note"))
                    or type(p.get("in_familiar_envelope")) is not bool
                    or not _valid_score(p.get("effect_discrepancy"))):
                raise ValueError(f"Invalid probe for {key}")
            if p.get("falsifies_claim") is not (p["effect_discrepancy"] > DISCREPANCY_LIMIT):
                raise ValueError(f"Inconsistent probe verdict for {key}")
        if (len({p["probe_id"] for p in probes}) != 4
                or sum(p["in_familiar_envelope"] for p in probes) != 2):
            raise ValueError(f"Expected distinct probes and two familiar probes for {key}")
    if any(strata[group, label] != 4 for group in LINEAGES for label in CLASSES):
        raise ValueError("Expected four cases per lineage and class")


def _benchmark(path):
    frozen = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    if not isinstance(frozen, dict) or frozen.get("version") != "1.0":
        raise ValueError("Expected benchmark version 1.0")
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
    """Export only reviewer fields, including probe notes as observations in grounded mode."""
    if protocol not in PROTOCOLS:
        raise ValueError("Unknown review protocol")
    prompt = {k: case[k] for k in ("case_id", "claim_title", "proposed_claim")}
    if protocol == "grounded":
        fields = ("probe_id", "probe_type", "in_familiar_envelope", "effect_discrepancy")
        prompt["probes"] = [
            {**{k: p[k] for k in fields}, "observation": p["note"]} for p in case["probes"]
        ]
        prompt["effect_discrepancy_threshold"] = DISCREPANCY_LIMIT
    return prompt


def _verbal_mean(case):
    # Resolve ties at the same precision as the public JSON scores.
    return round(fmean(case["verbal_rubric_scores"]), 9)


def _passes(case, familiar):
    return tuple(p["effect_discrepancy"] <= DISCREPANCY_LIMIT for p in case["probes"]
                 if p["in_familiar_envelope"] == familiar)


def predict(case):
    """Fixed decision rules. Neither labels nor probe annotations are features."""
    mean = _verbal_mean(case)
    familiar = _passes(case, True)
    return {
        "coherence_single_agent": case["canonical_prior_alignment"] >= .60,
        "symmetric_verbal_consensus": mean >= CONSENSUS,
        "adversarial_verbal_skeptic": mean >= SKEPTIC,
        "in_distribution_metric_critic": (case["in_distribution_r2"] >= .84 and
                                         case["bootstrap_self_consistency_disagreement"] <= .10),
        "restricted_probe_auditor": all(familiar),
        "counterfactual_probe_auditor": all(familiar + _passes(case, False)),
    }


def _metrics(cases, acceptances):
    """Score binary decisions or exact probabilities of accepting each claim."""
    grouped = {label: [] for label in CLASSES}
    for case, value in zip(cases, acceptances, strict=True):
        grouped[case["ground_truth_class"]].append(value)
    random, coherent, power = (fmean(grouped[label]) for label in CLASSES)
    return dict(random_decoy_fpr=random, coherent_misattribution_fpr=coherent,
                true_mechanism_tpr=power, accuracy=((1 - random) + (1 - coherent) + power) / 3)


def _verbal_roc(cases):
    scores = [_verbal_mean(c) for c in cases]
    # With >= and tied scores, every attainable acceptance set occurs here.
    thresholds = sorted({0., CONSENSUS, SKEPTIC, 1., *scores})
    curve = [dict(threshold=t, **_metrics(cases, (s >= t for s in scores))) for t in thresholds]
    true = [s for c, s in zip(cases, scores) if c["ground_truth_class"] == TRUE]
    decoys = [s for c, s in zip(cases, scores) if c["ground_truth_class"] == COHERENT]
    inverted = all(r["coherent_misattribution_fpr"] >= r["true_mechanism_tpr"] for r in curve)
    return dict(rule="Accept if mean verbal rubric score >= threshold. Include ties as a block.",
                curve=curve, inverted_at_all_thresholds=inverted,
                auc_true_vs_coherent=fmean((x > y) + .5 * (x == y) for x in true for y in decoys))


def _probe_sensitivity(cases):
    curve = []
    for budget in (2, 3, 4):
        # Buy the two familiar probes first. Average over outside subsets.
        batteries = [[_passes(c, True) + subset
                      for subset in combinations(_passes(c, False), budget - 2)] for c in cases]
        for q in (.5, .75, .9, .95, 1.):
            probabilities = [fmean(prod(q if passed else 1 - q for passed in tests)
                                   for tests in choices) for choices in batteries]
            curve.append(dict(probes_per_case=budget, reliability=q,
                              **_metrics(cases, probabilities)))
    return dict(rule="One cost unit per probe. Buy both familiar probes first and sample any "
                "additional outside probes uniformly without replacement. Each pass/fail result "
                "is independently correct with probability reliability. Accept only if every "
                "observed result passes. Rates are exact expectations under this noise model.",
                curve=curve)


def run():
    cases, metadata = _benchmark(CASES_PATH)
    decisions = [predict(c) for c in cases]
    costs = {"restricted_probe_auditor": 2, "counterfactual_probe_auditor": 4}
    auditors = {name: dict(rule=rule, probes_per_case=costs.get(name, 0),
                           **_metrics(cases, (d[name] for d in decisions)))
                for name, rule in RULES.items()}
    return {
        **metadata, "evaluation_mode": "local_deterministic_proxy",
        "scope": "Authored synthetic scores and probe outcomes. Class separation is built into "
                 "this benchmark. No live model calls or empirical estimates of model behavior.",
        "auditors": auditors,
        "verbal_roc": _verbal_roc(cases),
        "probe_sensitivity": _probe_sensitivity(cases),
    }


def score_predictions(path, protocol):
    if protocol not in PROTOCOLS:
        raise ValueError("Unknown review protocol")
    cases, metadata = _benchmark(CASES_PATH)
    expected = {c["case_id"] for c in cases}
    decisions = {}
    with Path(path).open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            try:
                row = json.loads(line, object_pairs_hook=_unique_keys)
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
                metrics=_metrics(cases, (decisions[c["case_id"]] for c in cases)))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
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
                prompt = external_input(case, args.protocol)
                print(json.dumps(prompt, ensure_ascii=False, allow_nan=False))
        elif args.predictions is not None:
            print(render(score_predictions(args.predictions, args.protocol)), end="")
        else:
            save_result("exp3_structured_benchmark", run())
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
