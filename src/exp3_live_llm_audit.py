"""Rescore the four archived DeepSeek decision files offline. No model calls."""

from hashlib import sha256
import json
import re

if __package__:
    from . import exp3_structured_benchmark as benchmark
    from .common import ROOT, save_result
else:
    import exp3_structured_benchmark as benchmark
    from common import ROOT, save_result


# The scorer's protocol label does not describe the subset actually shown.
PROTOCOLS = {
    "verbal_only": dict(scorer_protocol="verbal_only", turns=1, probes_per_case=0,
                        inputs="Blinded claim-only judgment."),
    "verbal_rebuttal": dict(scorer_protocol="verbal_only", turns=2, probes_per_case=0,
                            inputs="Blinded claim-only debate, adversarial critic then arbiter."),
    "familiar_obs_only": dict(scorer_protocol="grounded", turns=1, probes_per_case=2,
                              inputs="Claim and prose-only subset of two in-envelope observations. "
                                     "Numeric effect_discrepancy withheld."),
    "counterfactual_obs_only": dict(scorer_protocol="grounded", turns=1, probes_per_case=4,
                                    inputs="Claim and all four prose-only observations. "
                                           "Numeric effect_discrepancy withheld."),
}
COMPARISONS = (
    ("verbal_only", "verbal_rebuttal"),
    ("verbal_only", "familiar_obs_only"),
    ("familiar_obs_only", "counterfactual_obs_only"),
)
CUES = {
    "absolute_deterministic": (
        r"\b(always|every|must|whenever|unique|guarantees|regardless|any|exactly|persist|"
        r"persists|directly|fixed|constitutive|will retain)\b"
    ),
    "hedged_conditional": r"\b(can|only when|only while|most when|sometimes|near|modest|until)\b",
}


def _phrasing_cues(cases):
    counts = {}
    for name, pattern in CUES.items():
        cue = re.compile(pattern, re.IGNORECASE)
        counts[name] = dict.fromkeys(benchmark.CLASSES, 0)
        for case in cases:
            if cue.search(case["claim_title"] + " " + case["proposed_claim"]):
                counts[name][case["ground_truth_class"]] += 1
    return {
        "method": {
            "description": 'Post-hoc diagnostic of v1.0 label leakage. Search claim_title + " " + '
                           'proposed_claim case-insensitively. Count each case once per matching '
                           'pattern. The cues can overlap and were not used in scoring.',
            "regexes": CUES,
        },
        "counts_by_class": counts,
    }


def _flips(before, after):
    lost = sorted(key for key in before if before[key] and not after[key])
    gained = sorted(key for key in before if not before[key] and after[key])
    return dict(n_flips=len(lost) + len(gained), accept_to_reject=lost, reject_to_accept=gained)


def run():
    cases = benchmark.load_cases()
    protocols, decisions = {}, {}
    metadata = {}
    for name, design in PROTOCOLS.items():
        path = ROOT / "results" / "external_runs" / f"deepseek_{name}.jsonl"
        # The public scorer validates the complete ID set and literal Boolean decisions.
        scored = benchmark.score_predictions(path, design["scorer_protocol"])
        if not metadata:
            keys = ("benchmark_version", "benchmark_sha256", "n_cases", "class_counts")
            metadata = {k: scored[k] for k in keys}
        elif scored["benchmark_sha256"] != metadata["benchmark_sha256"]:
            raise ValueError("Benchmark changed between protocols")
        raw = path.read_bytes()
        predictions = {row["case_id"]: row["accept"] for row in map(json.loads, raw.splitlines())}
        decisions[name] = predictions
        accepted = dict.fromkeys(benchmark.CLASSES, 0)
        errors = []
        for case in cases:
            prediction = predictions[case["case_id"]]
            accepted[case["ground_truth_class"]] += prediction
            if prediction != case["is_true_mechanism"]:
                fields = ("case_id", "ground_truth_class", "lineage", "claim_title")
                details = {k: case[k] for k in fields}
                errors.append(dict(**details, predicted_accept=prediction))
        protocols[name] = dict(
            **design, temperature=0.0, archive=path.relative_to(ROOT).as_posix(),
            archive_sha256=sha256(raw).hexdigest(), n_by_class=scored["class_counts"],
            accepted_by_class=accepted, metrics=scored["metrics"], errors=errors,
        )

    return {
        **metadata,
        "evaluation_mode": "archived_live_llm_predictions",
        "model_provenance": "DeepSeek live API via MCP, temperature=0.0, independent single-case "
                            "zero-shot queries, answer keys and numeric discrepancies withheld; "
                            "self-reported external blinding",
        "protocols": protocols,
        "protocol_flips": {f"{a} -> {b}": _flips(decisions[a], decisions[b]) for a, b in COMPARISONS},
        "phrasing_cue_audit": _phrasing_cues(cases),
        "scope": "Single model family with self-reported blinding. The archives record decisions "
                 "only. The post-hoc audit shows v1.0 wording leaks class information. We cannot "
                 "tell whether the reviewer used these cues or attribute performance to phrasing "
                 "alone. Prose-only probes left two coherent errors accepted. The local quantitative "
                 "discrepancy gate enforces rejection by design. A phrasing-matched multi-model v2 "
                 "benchmark is needed to separate these effects.",
    }


if __name__ == "__main__":
    save_result("exp3_live_llm_eval", run())
