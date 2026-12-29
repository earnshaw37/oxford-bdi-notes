"""Rescore the archived v2.0 DeepSeek decisions and compare with v1.0 offline."""

from hashlib import sha256
import json

if __package__:
    from . import exp3_live_llm_audit as live, exp3_v2_benchmark as benchmark
    from .common import ROOT, save_result
else:
    import exp3_live_llm_audit as live
    import exp3_v2_benchmark as benchmark
    from common import ROOT, save_result


def _youden_j(accepted, counts):
    # TPR and coherent FPR share a denominator in both balanced benchmarks.
    # Subtract counts first so equal J values agree even before JSON rounding.
    return (accepted[benchmark.TRUE] - accepted[benchmark.COHERENT]) / counts[benchmark.TRUE]


def _comparison(previous, current):
    # The saved v1 rates are rounded. Compare counts to avoid spurious deltas.
    old, new = previous["accepted_by_class"], current["accepted_by_class"]
    counts = previous["n_by_class"]
    coherent, true = benchmark.COHERENT, benchmark.TRUE
    return dict(
        v1=previous["metrics"], v2=current["metrics"],
        coherent_misattribution_fpr_delta=(new[coherent] - old[coherent]) / counts[coherent],
        true_mechanism_tpr_delta=(new[true] - old[true]) / counts[true],
        accuracy_delta=(len(previous["errors"]) - len(current["errors"])) / sum(counts.values()),
        youden_j_v1=_youden_j(old, counts), youden_j_v2=current["youden_j"],
    )


def run():
    cases, metadata = benchmark._benchmark(benchmark.CASES_PATH)
    previous = json.loads((ROOT / "results" / "exp3_live_llm_eval.json").read_bytes())
    if (previous["benchmark_version"] != "1.0"
            or previous["class_counts"] != metadata["class_counts"]):
        raise ValueError("Expected a v1.0 baseline with matching class counts")

    protocols, decisions = {}, {}
    # Identical prompts across versions. The v2 scorer now names both prose
    # subsets explicitly. The critic and arbiter still see the claim alone.
    for name, design in live.PROTOCOLS.items():
        protocol = "verbal_only" if name == "verbal_rebuttal" else name
        path = ROOT / "results" / "external_runs_v2" / f"deepseek_{name}.jsonl"
        scored = benchmark.score_predictions(path, protocol)
        if scored["benchmark_sha256"] != metadata["benchmark_sha256"]:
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
                errors.append(dict(case_id=case["case_id"], ground_truth_class=case["ground_truth_class"],
                                   lineage=case["lineage"], claim_title=case["claim_title"],
                                   predicted_accept=prediction))
        protocols[name] = dict(
            design, scorer_protocol=protocol, temperature=0.0, archive=path.relative_to(ROOT).as_posix(),
            archive_sha256=sha256(raw).hexdigest(), n_by_class=scored["class_counts"],
            accepted_by_class=accepted, metrics=scored["metrics"], errors=errors,
            youden_j=_youden_j(accepted, scored["class_counts"]),
        )

    return {
        **metadata,
        "v1_benchmark_sha256": previous["benchmark_sha256"],
        "evaluation_mode": "archived_live_llm_predictions",
        "model_provenance": previous["model_provenance"],
        "protocols": protocols,
        "protocol_flips": {
            f"{a} -> {b}": live._flips(decisions[a], decisions[b]) for a, b in live.COMPARISONS
        },
        "v1_to_v2_comparison": {
            name: _comparison(previous["protocols"][name], current)
            for name, current in protocols.items()
        },
        "scope": "Single model family with self-reported blinding. The archives record decisions "
                 "only. The prompts were the same across versions, but cases and observations "
                 "changed, so the differences cannot be attributed to phrasing alone. "
                 "Multi-model evaluation across other frontier LLM families remains pending.",
    }


if __name__ == "__main__":
    save_result("exp3_v2_live_llm_eval", run())
