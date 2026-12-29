"""Mechanism checks, reproducibility and portability of the public notebook."""

import getpass
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from collections import Counter
from decimal import Decimal
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
from urllib.parse import urlsplit

import numpy as np
from PIL import Image
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import exp1_energy_hierarchy as cell, exp2_geo_confrontation as geo
from src import exp2_niche_nonautonomous as niche, exp3_agentic_rebuttal_audit as audit
from src import exp1_gi_confrontation as gi, exp3_structured_benchmark as structured, run_all
from src import exp1_gi_validation as validation, exp3_live_llm_audit as live
from src import exp3_v2_benchmark as v2, exp4_multiscale_emergence as tissue
from src import exp3_v2_live_llm_audit as live_v2
from src.common import render

FIGURES = (
    "fig1_energy_and_gi.png",
    "fig2_niche_and_deconvolution.png",
    "fig3_geo_spatial_stratification.png",
    "fig4_rebuttal_roc_and_audit.png",
    "fig5_multiscale_emergence.png",
)
NOTE_IMAGES = {
    "01_energy_hierarchy_observability.md": FIGURES[:1],
    "02_niche_nonautonomous_and_geo.md": FIGURES[1:3],
    "03_agentic_rebuttal_and_digital_cell_audit.md": FIGURES[3:4],
    "04_falsification_ledger.md": (),
    "05_anchor_architecture_audit.md": (),
    "06_multiscale_emergence_and_coarse_graining.md": FIGURES[4:],
}
ARCHIVES = {
    "verbal_only": "4e42091521fc76d6408522b73926e33bb4b3e66c62d3dc4e6a0717e19fb29ef5",
    "verbal_rebuttal": "65aa86f3bbbb8d13005170187d7438d5b87ea3ae66e4bfb6ea1dd0558cbf8071",
    "familiar_obs_only": "92b0e2181b0bc88b3f44592b11363bce7e8ea67a72ca57f008729ccf56de879b",
    "counterfactual_obs_only": "27fc212bcb3583fb8829baa4c4c5656c682b3b0f2330a9a7ac0b7a2e2484b531",
}
ARCHIVES_V2 = {
    "verbal_only": "340d016ac77c90b75ab91a22476d4791f2cbde5cadea7d3b06f2ff5456dde670",
    "verbal_rebuttal": "a57377224ccfb48d8a0928a767b9d61637fb0bcfab9e7b745a0dc8189e3b774a",
    "familiar_obs_only": "3020aa1f0286a890fb28df226a6482d19d5f4ec2bf8200b71a36b1d144e22a55",
    "counterfactual_obs_only": "0246906b8d00cbdb908804959d8332b16cbfd9f16b720ba16037b13b7e0f48ab",
}


def saved(stem):
    return json.loads((ROOT / "results" / f"{stem}.json").read_text(encoding="utf-8"))


def test_pool_is_conserved_and_control_matches_below_capacity():
    counts = np.arange(cell.N_GENES + 1)
    genes = cell.draw(np.random.default_rng(5), counts)
    np.testing.assert_array_equal(genes.sum(axis=1), counts)
    load, allocated, assembly = cell.host(genes)
    _, requested, unconstrained = cell.host(genes, np.inf)
    np.testing.assert_allclose(allocated.sum(axis=1), np.minimum(load, cell.CAPACITY))
    assert np.all((allocated >= 0) & (allocated <= requested))
    assert np.all((assembly > 0) & (assembly <= unconstrained))
    below = load <= cell.CAPACITY
    np.testing.assert_allclose(assembly[below], unconstrained[below])
    assert np.all(assembly[~below] < unconstrained[~below])


def test_cliff_upper_tail_and_sign_epistasis():
    data = cell.severity(2026)
    finite, free = data["finite"], data["unconstrained"]
    assert finite["max_median_step"] > .4 > free["max_median_step"]
    assert finite["by_disruption"][4]["q99_over_median"] > 8
    assert free["by_disruption"][4]["q99_over_median"] < 2
    effects = cell.epistasis()
    naive, stressed = effects["finite"]["relief_effect"]
    assert naive < 0 < stressed
    assert (effects["unconstrained"]["relief_effect"] < 0).all()


def test_cubic_fixed_points_and_hysteresis():
    cycle = cell.load_cycle()
    loads = cycle["load"]
    drive = cell.drive(loads, np.minimum(loads, cell.CAPACITY))
    up, down = map(np.array, (cycle["increasing_x"], cycle["decreasing_x"]))
    for x in (up, down):
        np.testing.assert_allclose(x - x**3 + drive, 0, atol=1e-12)
        assert np.all(1 - 3*x**2 < 0)
    inside = (loads > cell.LOW) & (loads < cell.HIGH)
    np.testing.assert_array_equal((up < 0) & (down > 0), inside)


def test_critical_slowing_on_stable_branch():
    r = cell.relaxation_ramp()
    loads, x = r["load"], r["lower_branch_x"]
    assert np.all(np.diff(loads) > 0) and loads[-1] < cell.HIGH
    assert np.all(np.diff(r["settling_steps"]) > 0)
    assert np.all(np.diff(r["linear_relaxation_time"]) > 0)
    np.testing.assert_allclose(r["linear_relaxation_time"], 1 / (3*x**2 - 1))
    np.testing.assert_allclose(r["settling_time"], r["dt"] * r["settling_steps"])
    # Independently verify first entry into tolerance at the closest load.
    state = x[-1] + r["initial_displacement"]
    h = cell.drive(loads[-1], cell.CAPACITY)
    for _ in range(r["settling_steps"][-1]):
        assert abs(state - x[-1]) > r["tolerance"]
        state += r["dt"] * (state - state**3 + h)
    assert abs(state - x[-1]) <= r["tolerance"]


def test_split_and_observability_bound():
    train, test, ramp, models = cell.experiment(2026)
    keys = lambda t: set(map(tuple, t.snapshot[::2, :cell.N_GENES]))
    assert not keys(train) & (keys(test) | keys(ramp))
    assert not keys(test) & keys(ramp)
    np.testing.assert_array_equal(test.snapshot[::2], test.snapshot[1::2])
    y, p, repaired = cell.predict(models, test)
    diff = y[::2] != y[1::2]
    assert diff.any()
    assert np.all((test.load[::2][diff] > cell.LOW) & (test.load[::2][diff] < cell.HIGH))
    np.testing.assert_allclose(p[::2], p[1::2])
    accuracy = np.mean((p >= .5) == y)
    assert .90 < accuracy <= 1 - diff.mean() / 2
    assert np.mean((repaired >= .5) == y) > accuracy


def test_single_well_has_no_history_signal():
    delta, static, _ = cell.audit_case(123, null=True)["hysteresis"]
    assert len(delta) and np.all(delta == 0) and np.all(static == 0)


def test_both_static_readouts_attain_paired_bayes_bound():
    r = cell.performance(2026)
    assert r["example"]["snapshot_max_gap"] == 0
    for key in ("static_p", "mlp_p"):
        assert r["example"][key][0] == r["example"][key][1]
    for stratum in ("all", "subcritical", "bistable", "supercritical", "discordant"):
        row = r[stratum]
        bound = 1 - row["discordant_pairs"] / (2 * row["genotypes"])
        assert row["paired_accuracy_ceiling"] == pytest.approx(bound)
        assert row["static_accuracy"] == pytest.approx(bound)
        assert row["mlp_accuracy"] == pytest.approx(bound)
    assert r["discordant"]["mlp_accuracy"] == .5 < r["discordant"]["dynamic_accuracy"]


def test_skew_masks_history_and_early_assay_degrades():
    core = saved("exp1_energy_hierarchy")["held_out"]["all"]
    skew = cell.skewed_noisy(2026)
    ceiling = 1 - .15 * core["discordant_pairs"] / core["genotypes"]
    assert skew["static_accuracy_ceiling"]["all"] == pytest.approx(ceiling)
    assert skew["history_weights"] == pytest.approx({"low": .85, "high": .15})
    for model in ("static_accuracy", "mlp_accuracy"):
        assert core[model] < skew[model]["all"] <= ceiling
        assert skew[model]["discordant"] <= .85
    curve = skew["noise_sweep"]
    assert curve[0]["sigma_obs"] == 0 and np.all(np.diff([r["sigma_obs"] for r in curve]) > 0)
    for key in ("all", "discordant"):
        acc = [r["dynamic_accuracy"][key] for r in curve]
        assert acc[0] == 1 and np.all(np.diff(acc) < 0)
        assert acc[-1] > skew["static_accuracy_ceiling"][key]


@pytest.mark.parametrize("regime", niche.REGIMES)
def test_primary_fit_does_not_identify_the_effect(regime):
    r = niche.run()["regimes"][regime]
    assert r["id"]["static"]["r2"] > .9
    assert r["transfer"]["static"]["r2"] < 0 < .9 < r["transfer"]["repair"]["r2"]
    assert r["do_k"]["truth_mean_delta"] > 0
    assert r["do_m"]["truth_mean_delta"] == 0
    assert r["do_m"]["static"]["wrong_sign_rate"] is None
    if regime == "simpson_reversal":
        assert r["primary_bulk_proliferation_spearman"] > 0
        assert r["do_k"]["static"]["wrong_sign_rate"] == 1
        assert r["proxy_controls"]["permuted_phi_id"]["r2"] < 0
    else:
        assert r["primary_bulk_proliferation_spearman"] < 0
        assert r["do_k"]["static"]["wrong_sign_rate"] == 0
        assert r["do_m"]["static"]["mean_delta"] > .05
    benign = niche.audit_case(2026, null=True, regime=regime)
    assert np.all(benign["do_k"][0] == 0) and np.all(benign["do_m"][0] > 0)


def test_deconvolution_noise_exposes_transfer_boundary():
    result = niche.run()
    a, b = result["regimes"].values()
    assert result["design"]["assay_noise_sd"] == .08
    for task in ("id", "transfer", "do_k", "do_m"):
        assert a[task]["noisy_repair"] == b[task]["noisy_repair"]
        assert a[task]["repair"] == b[task]["repair"]
    assert a["id"]["noisy_repair"]["rmse"] > a["id"]["repair"]["rmse"]
    assert a["transfer"]["noisy_repair"]["r2"] < 0
    assert 0 < a["do_k"]["noisy_repair"]["mean_delta"] < a["do_k"]["repair"]["mean_delta"]
    assert a["do_m"]["noisy_repair"]["delta_rmse"] < a["do_m"]["static"]["delta_rmse"]


def test_phase_boundary_and_verbal_reversal():
    start = audit.acceptance(0, 0, 0)
    end = audit.acceptance(0, 8, 0)
    assert end[0] < start[0] and end[1] > start[1] and end[2] < start[2]
    assert audit.acceptance(.98, 8, 0)[1] > .5
    assert audit.critical_tau(0, 8) < audit.critical_tau(.98, 8)
    for rho in audit.RHOS:
        tau = audit.critical_tau(rho, 8)
        a, b, c = audit.acceptance(rho, 8, tau)
        assert max(a, b, 1 - c) == pytest.approx(.1)
        grounded = audit.acceptance(rho, 8, tau + .01)
        assert max(grounded[:2]) < .1 and grounded[2] > .9
    for check in audit.phase_diagram(2026)["simulation_checks"]:
        np.testing.assert_allclose(check["observed"], check["exact"], atol=.015)


def test_verbal_roc_is_inverted_even_after_serialization():
    d = saved("exp3_agentic_audit")["debate"]
    assert d["mean_verbal_vote"][2] < d["mean_verbal_vote"][1]
    skeptic = d["adversarial_skepticism"]
    assert skeptic["tau"] == 0
    for rho in audit.RHOS:
        rows = [v for v in skeptic["curve"] if v["rho"] == rho]
        assert [v["delta"] for v in rows] == [0, .25, .5, .75, 1, 1.25, 1.5, 2]
        for v in rows:
            assert v["coherent_decoy_fpr"] > v["true_cross_scale_tpr"] > 0
            expected = audit.acceptance(rho, skeptic["T"], 0, v["delta"])
            np.testing.assert_allclose([v["random_decoy_fpr"], v["coherent_decoy_fpr"],
                                        v["true_cross_scale_tpr"]], expected, atol=5e-10)
        for metric in ("coherent_decoy_fpr", "true_cross_scale_tpr"):
            assert np.all(np.diff([v[metric] for v in rows]) < 0)
    with pytest.raises(ValueError):
        audit.acceptance(0, 8, 0, -.1)


def test_weighted_id_critic_uses_paired_genotype_split():
    case = cell.audit_case(2026, low=.85)
    scores, errors, _ = audit.inspect(case, ("ramp", "hysteresis"), ("id",))
    y, static, _ = case["id"]
    half = len(y) // 2
    # Exact 17-to-3 replication gives an independent check of weighted R².
    idx = np.repeat(np.arange(half), np.tile([17, 3], half // 2))
    r2 = 1 - np.mean((y[idx] - static[idx])**2) / np.var(y[idx])
    assert 1 - scores["id_only"]**2 == pytest.approx(r2)
    assert errors["hysteresis"] > .5
    # Neither outcomes nor second-half predictions enter self-consistency.
    y[:] = 1 - y
    static[half:] = 0
    changed = audit.inspect(case, ("ramp", "hysteresis"), ("id",))[0]
    key = "in_distribution_self_consistency"
    assert scores[key] == changed[key]


def test_live_auditors_and_negative_controls():
    out = audit.run()["audit"]
    assert out["training_runs_per_world"] == 24
    strict = "id_critic_stricter_R2_0.84"
    for module in ("energy_balanced", "energy_skewed", "niche_sign_aligned", "niche_simpson"):
        metric = "id" if module.startswith("energy") else "transfer"
        critics = out[module]["auditors"]
        assert set(critics) == {"grounded", "restricted", "id_only", "in_distribution_self_consistency"}
        assert all(c["detection_rate"] == 0 for name, c in critics.items() if name != "grounded")
        full = critics["grounded"]
        assert full["detection_rate"] == 1
        assert full["false_alarm_rate"] == 0
        assert full["mean_rmse_gain_if_repair_on_flag"][metric] > .1
        assert out[module][strict]["detection_rate"] == (.75 if module == "energy_balanced" else 0)
        assert out[module][strict]["false_alarm_rate"] == 0
        probes = out[module]["probes"]
        if module.startswith("energy"):
            assert probes["hysteresis"]["detection_rate"] == 1
            assert probes["hysteresis"]["false_alarm_rate"] == 0
        else:
            assert probes["do_m"]["detection_rate"] == (module == "niche_sign_aligned")
            assert probes["do_k"]["detection_rate"] == (module == "niche_simpson")
    assert render(out) == render(saved("exp3_agentic_audit")["audit"])


def test_marker_separation_partial_and_permutation():
    labels = geo.classify_rois(np.array([1., -.5, 0., .2, .4]), np.array([.5, .8, -1., 0., .3]))
    assert labels.tolist() == ["KRT-rich", "MEL-rich", "low_signal", "interface", "interface"]
    assert geo.rho([1, 2, 3], [1, 1, 1]) is None
    assert geo.rho(range(6), range(6), range(6)) is None
    result = geo.blocked_test([1, 2, 3], [1, 2, 3], ["A"] * 3)
    assert result["exact_two_sided_p"] == pytest.approx(1/3)


def test_geo_download_is_opt_in_and_reuses_cache(tmp_path, monkeypatch):
    calls = []

    def fake_retrieve(url, target):
        calls.append(url)
        with tarfile.open(target, "w"):
            pass

    monkeypatch.setattr(geo, "urlretrieve", fake_retrieve)
    name = "GSE291160_RAW.tar"
    with pytest.raises(FileNotFoundError):
        geo.cached_file(tmp_path, name, False)
    for _ in range(2):
        assert geo.cached_file(tmp_path, name, True) == tmp_path / name
    assert calls == [f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE291nnn/GSE291160/suppl/{name}"]


def test_single_cell_denominators():
    sc = saved("exp2_geo_confrontation")["GSE291160"]
    assert len(sc["samples"]) == 4
    pooled = sc["pooled"]
    assert pooled["n_cells"] == sum(s["n_cells"] for s in sc["samples"].values()) == 8000
    for tab in [pooled, *sc["samples"].values(), sc["sensitivity_min_1_gene"]]:
        groups = tab["groups"].values()
        assert sum(g["n"] for g in groups) == tab["n_cells"]
        assert sum(g["DES_sum"] for g in groups) == tab["DES_sum"]
        for key in ("DES_fraction", "DES_fraction_depth_normalized"):
            assert sum(g[key] for g in groups) == pytest.approx(1.)
        for g in groups:
            if g["n"]:
                assert g["DES_mean_per_cell"] == pytest.approx(g["DES_sum"] / g["n"])
            else:
                assert g["DES_mean_per_cell"] is None
        k, m = (tab["groups"][name] for name in ("KRT-like", "MEL-like"))
        for key, ratio in tab["KRT_over_MEL_mean_ratio"].items():
            if k["n"] and m["n"] and m[key]:
                assert ratio == pytest.approx(k[key] / m[key])
                assert ratio > 1
            else:
                assert ratio is None
    assert pooled["KRT_over_MEL_mean_ratio"]["DES_mean_per_cell_per_10000"] > 40


def test_per_cell_normalization_averages_fractions_including_zeros():
    scores = {"DES_sum": np.array([4, 0, 2, 0]), "depth": np.array([100, 200, 500, 0]),
              "KRT_genes": np.array([2, 2, 0, 0]), "MEL_genes": np.array([0, 0, 2, 0]),
              "KRT": np.array([1, 1, 0, 0]), "MEL": np.array([0, 0, 1, 0]),
              "DES": np.ones(4), "PROL": np.zeros(4)}
    tab = geo.summarize_cells(scores)
    assert tab["groups"]["KRT-like"]["DES_mean_per_cell_per_10000"] == 200
    assert tab["groups"]["other"]["DES_mean_per_cell_per_10000"] is None
    assert tab["KRT_over_MEL_mean_ratio"] == {
        "DES_mean_per_cell": 1, "DES_mean_per_cell_per_10000": 5}
    scores["DES_sum"][:] = 0
    assert all(v is None for v in geo.summarize_cells(scores)["KRT_over_MEL_mean_ratio"].values())


def test_four_way_split_reconstructs_mixed_and_removes_positive_rho():
    w = saved("exp2_geo_confrontation")["GSE291159"]
    rows = w["rois"]
    k, m, d, p = (np.array([r[key] for r in rows]) for key in ("KRT", "MEL", "DES", "PROL"))
    for gap in (.25, .5, 1.):
        labels = geo.classify_rois(k, m, gap)
        if gap == .5:
            np.testing.assert_array_equal(labels, [r["stratum"] for r in rows])
            strata, mixed = w["strata"], w["mixed_combined"]
            assert {s: r["n"] for s, r in strata.items()} == {
                "KRT-rich": 20, "MEL-rich": 17, "interface": 7, "low_signal": 4}
            assert np.all((k[labels == "interface"] > 0) & (m[labels == "interface"] > 0))
        else:
            strata = w["sensitivity_gap"][str(gap)]
            mixed = w["mixed_combined_sensitivity_gap"][str(gap)]
        np.testing.assert_array_equal(labels == "low_signal", (k <= 0) & (m <= 0))
        for name, stats in strata.items():
            mask = labels == name
            assert mask.sum() == stats["n"]
            assert geo.rho(d[mask], p[mask]) == pytest.approx(stats["DES_PROL_rho"])
        both = np.isin(labels, ("interface", "low_signal"))
        assert both.sum() == mixed["n"]
        assert geo.rho(d[both], p[both]) == pytest.approx(mixed["DES_PROL_rho"])
        assert mixed["DES_PROL_rho"] > 0 >= strata["interface"]["DES_PROL_rho"]


def test_spatial_pairing_from_exported_coordinates():
    w = saved("exp2_geo_confrontation")["GSE291159"]
    rows = w["rois"]
    assert len(rows) == w["pooled"]["n"] == sum(g["n"] for g in w["strata"].values()) == 48
    assert len({r["slide"] for r in rows}) == 4
    assert geo.rho(*[[r[k] for r in rows] for k in ("DES", "PROL", "KRT", "MEL")]) == pytest.approx(
        w["pooled"]["partial_KRT_MEL"])
    nearest = w["nearest"]
    blocks = {c["cluster"]: c["rois"] for c in nearest["clusters"]}
    assert len(nearest["pairs"]) + nearest["unmatched_MEL"] == w["strata"]["MEL-rich"]["n"]
    for pair in nearest["pairs"]:
        group = pair["cluster"]
        members = {r["roi"]: r for r in rows if r["slide"] == group.split(" #")[0]
                   and r["roi"] in blocks[group]}
        m = members[pair["MEL_roi"]]
        assert m["stratum"] == "MEL-rich"
        distances = {i: np.linalg.norm(np.array(m["xy"]) - r["xy"]) for i, r in members.items()
                     if r["stratum"] == "KRT-rich"}
        assert distances[pair["KRT_roi"]] == min(distances.values()) == pytest.approx(pair["distance"])


def test_repeatability():
    for run in (cell.run, niche.run, lambda: audit.run(repeats=1)):
        assert render(run()) == render(run())


def test_cached_geo_matches_public_summary():
    cache = ROOT / "data_cache"
    if not all((cache / name).is_file() for name in geo.FILES):
        pytest.skip("Optional GEO inputs are absent")
    assert render(geo.run(cache)) == render(saved("exp2_geo_confrontation"))


def test_strict_json():
    paths = list((ROOT / "results").glob("*.json"))
    assert {p.stem for p in paths} == {
        "exp1_energy_hierarchy", "exp1_gi_confrontation", "exp1_gi_validation", "exp2_niche_toy",
        "exp2_geo_confrontation", "exp3_agentic_audit", "exp3_structured_benchmark",
        "exp3_live_llm_eval", "exp3_v2_benchmark", "exp3_v2_live_llm_eval",
        "exp4_multiscale_emergence",
    }
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        assert raw == render(json.loads(raw))


def test_public_numbers_and_local_links():
    # Compare decimals including signs and scientific notation. The design
    # strings in the JSON also contain thresholds and model coefficients.
    def decimals(text):
        pattern = r"([-+]?\d+\.\d+(?:[Ee][-+]?\d+)?)(%?)"
        return {Decimal(n) / 100 if percent else Decimal(n)
                for n, percent in re.findall(pattern, text.replace("−", "-"))}

    results = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "results").glob("*.json")}
    notes = sorted((ROOT / "notes").glob("*.md"))
    assert [doc.name for doc in notes] == list(NOTE_IMAGES)
    for doc in [ROOT / "README.md", *notes]:
        raw = doc.read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)]*)\)", raw):
            assert link and not re.search(r"\s", link), (doc.name, link)
            url = urlsplit(link)
            if url.scheme or url.netloc:
                # Check HTTPS syntax offline, independent of publisher availability.
                assert url.scheme == "https" and url.hostname and url.username is None, link
            else:
                target = (doc.parent / url.path).resolve()
                assert not Path(url.path).is_absolute() and target.is_relative_to(ROOT), link
                assert target.exists(), (doc.name, link)
        images = re.findall(r"!\[[^]]*\]\(([^)]*)\)", raw)
        expected = FIGURES if doc.name == "README.md" else NOTE_IMAGES[doc.name]
        assert [(doc.parent / link).resolve() for link in images] == [
            ROOT / "figures" / name for name in expected]
        if doc.name == "05_anchor_architecture_audit.md":
            continue  # The cited papers supply the numerical evidence for this note.
        body = re.sub(r"\[DOI [^\]]+\]|https?://[^)]+|MITNC-1\.[01]\b", "", raw)
        experiment = re.match(r"0([123])_", doc.name)
        prefix = "exp" + experiment[1] if experiment else "exp"
        evidence = " ".join(data for name, data in results.items() if name.startswith(prefix))
        if doc.name.startswith("06_"):
            evidence = results["exp4_multiscale_emergence.json"]
        missing = decimals(body) - decimals(evidence)
        assert not missing, (doc.name, missing)


def private_names():
    host = socket.gethostname()
    private = {getpass.getuser(), Path.home().name, host, host.split(".")[0]}
    private.update(os.environ.get(k) for k in ("USER", "LOGNAME", "USERNAME", "COMPUTERNAME",
                                                "HOSTNAME"))
    if os.name == "posix":
        import grp
        import pwd
        private.add(pwd.getpwuid(os.getuid()).pw_name)
        for gid in {os.getgid(), *os.getgroups()}:
            try:
                private.add(grp.getgrgid(gid).gr_name)
            except KeyError:
                pass  # Some environments expose a numeric group without a name.
    return {name for name in private if name}


def check_public_png(raw):
    # Allow only image data, physical resolution and required structural chunks.
    # This also excludes compressed text, EXIF, creation times and trailing metadata.
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    pos, chunks = 8, []
    while pos < len(raw):
        length, tag = struct.unpack_from(">I4s", raw, pos)
        chunks.append(tag)
        pos += length + 12
    assert pos == len(raw) and chunks[:2] == [b"IHDR", b"pHYs"]
    assert set(chunks[2:-1]) == {b"IDAT"} and chunks[-1] == b"IEND"
    with Image.open(BytesIO(raw)) as image:
        assert image.size == (2800, 1400)
        assert image.info["dpi"] == pytest.approx((200, 200), abs=.01)
        image.verify()
    forbidden = private_names() | {str(Path.home()), str(ROOT), "/" + "home" + "/",
                                   "Software", "CreationTime", "Creation Time"}
    assert not any(item.encode() in raw for item in forbidden)
    assert not re.search(rb"(?:19|20)\d{2}[-/:]\d{2}[-/:]\d{2}|\d{2}:\d{2}:\d{2}", raw)


def test_public_figures_regenerate_from_json_alone(tmp_path):
    # A fresh interpreter can see only the plotting script and saved inputs here.
    scripts = tmp_path / "src"
    scripts.mkdir()
    script = shutil.copy(ROOT / "src" / "make_figures.py", scripts)
    inputs = tmp_path / "results"
    inputs.mkdir()
    for summary in (ROOT / "results").glob("*.json"):
        shutil.copy(summary, inputs)
    subprocess.run([sys.executable, "-B", script], cwd=tmp_path, check=True,
                   env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "mpl")})
    for base in (tmp_path, ROOT):
        assert {p.name for p in (base / "figures").glob("*.png")} == set(FIGURES)
    for name in FIGURES:
        actual = (tmp_path / "figures" / name).read_bytes()
        check_public_png(actual)
        assert actual == (ROOT / "figures" / name).read_bytes(), name


def test_public_tree_is_portable():
    # Walk the publication tree directly, including new files and this test.
    excluded = {".git", ".agents", ".aws", ".codex", ".venv", "venv", "__pycache__",
                ".pytest_cache", "data_cache"}
    paths = set()
    for where, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in excluded]
        paths.update(Path(where) / f for f in files if not f.endswith((".pyc", ".pyo")))
    assert ROOT / "README.md" in paths
    assert set((ROOT / "benchmarks").rglob("*.json")) == {structured.CASES_PATH, v2.CASES_PATH}
    assert {structured.CASES_PATH, v2.CASES_PATH} <= paths
    assert {ROOT / "figures" / name for name in FIGURES} <= paths
    assert {p.name for p in paths if p.parent == ROOT / "notes" and p.suffix == ".md"} == set(NOTE_IMAGES)
    for folder, names in (("external_runs", ARCHIVES), ("external_runs_v2", ARCHIVES_V2)):
        archives = ROOT / "results" / folder
        assert {p for p in paths if p.parent == archives and p.suffix == ".jsonl"} == {
            archives / f"deepseek_{name}.jsonl" for name in names}
    assert ROOT / "LICENSE" in paths
    names = [re.compile(rf"(?<![a-zA-Z0-9]){re.escape(name)}(?![a-zA-Z0-9])")
             for name in private_names()]
    absolute = re.compile(r'(?<![\w.:/])/(?:[\w.-]+)/|(?<!\w)[A-Za-z]:[\\/]|(?<!\w)[~]/')
    for path in paths:
        raw = str(path.relative_to(ROOT)) + "\n"
        if path.suffix.lower() == ".png":
            check_public_png(path.read_bytes())
        else:
            raw += path.read_text(encoding="utf-8")
        assert str(Path.home()) not in raw and str(ROOT) not in raw
        assert "/" + "home" + "/" not in raw
        local_text = re.sub(r"""https?://[^\s)"']+""", "", raw)
        assert not absolute.search(local_text), path.name
        assert not any(pattern.search(raw) for pattern in names), path.name


def test_gi_download_rejects_corruption_and_reuses_cache(tmp_path, monkeypatch):
    payload = gzip.compress(b"guide\tdata\n")
    calls = []

    def download(url, path):
        calls.append(url)
        path.write_bytes(data)

    monkeypatch.setattr(gi, "urlretrieve", download)
    with pytest.raises(FileNotFoundError):
        gi.cached_file(tmp_path)
    assert not calls
    for data in (b"error page", gzip.compress(b""), payload[:-3], payload[:-8] + bytes(8)):
        with pytest.raises(ValueError):
            gi.cached_file(tmp_path, True)
        assert not list(tmp_path.iterdir())
    data = payload
    for opt_in in (True, False, True):
        assert gi.cached_file(tmp_path, opt_in).read_bytes() == payload
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE116nnn/GSE116198/suppl/{gi.FILE}"
    assert calls == [url] * 5


def test_gi_symmetric_means_missingness_and_nonzero_controls(tmp_path):
    # Reorder hosts and include a nuisance readout. B comes first in the stream.
    cols = [(h, read, r) for h in reversed(gi.HOSTS)
            for read in ("Barcode Sequencing", "sgRNA Sequencing") for r in gi.CHANNELS]
    rows = ["\t" + "\t".join(labels) for labels in zip(*cols)]
    for pair, val in (("B++negative", 9), ("negative++B", 7), ("negative++negative", 10),
                      ("A++negative", 1), ("negative++A", 3), ("A++B", 6), ("B++A", 4),
                      ("A++A", 99), ("A++B", 11)):
        triple = [val, val + 2, val + 1]
        jurkat = ["", 13, ""] if val == 11 else triple
        fields = [999] * 3 + triple + [999] * 3 + jurkat
        rows.append(pair.replace("++", "_x++") + "_y\t" + "\t".join(map(str, fields)))
    path = tmp_path / gi.FILE
    path.write_bytes(gzip.compress(("\n".join(rows) + "\n").encode()))
    raw, screens = gi.aggregate(path)
    assert raw["rows"] == dict(total=9, single=4, same_gene=1, negative_negative=1, cross_gene=3)
    for host, s in screens.items():
        assert s.genes.tolist() == ["A", "B"]
        assert s.i.tolist() == [0] and s.j.tolist() == [1]
        np.testing.assert_array_equal(s.coverage["negative_median"], [10, 12, 11])
        np.testing.assert_allclose(s.single, [[-8] * 3, [-2] * 3])
        np.testing.assert_allclose(s.double, -5 if host == "Jurkat" else -3)
        assert s.coverage["excluded_incomplete_rows"] == int(host == "Jurkat")


def test_cached_gi_reconstruction_and_independent_checks():
    path = ROOT / "data_cache" / gi.FILE
    if not path.is_file():
        pytest.skip("Optional GSE116198 input is absent")
    raw, screens = gi.aggregate(path)
    result = saved("exp1_gi_confrontation")
    assert render(gi.analyze(raw, screens)) == render(result)
    for host, s in screens.items():
        output = result["cell_lines"][host]
        assert np.all(s.genes[s.i] < s.genes[s.j])
        keys = s.i * len(s.genes) + s.j
        assert len(np.unique(keys)) == len(s.double)
        np.testing.assert_array_equal(gi.features(s.a[:, 2], s.b[:, 2]),
                                      gi.features(s.b[:, 2], s.a[:, 2]))
        for split, train, test in gi.splits(s):
            assert not np.intersect1d(keys[train], keys[test]).size
            overlap = np.intersect1d(np.r_[s.i[train], s.j[train]], np.r_[s.i[test], s.j[test]])
            assert bool(len(overlap)) == (split == "pair_disjoint")
            m = output["prediction"][split]["all"]
            rep1, rep2 = s.double[test, :2].T
            mse = np.mean((rep1 - rep2)**2)
            assert m["replicate_rmse"] == pytest.approx(np.sqrt(mse))
            assert m["replicate_r2"] == pytest.approx(1 - mse * (1/rep1.var() + 1/rep2.var()) / 2)
            assert m["mean_reliability_r2"] == pytest.approx(1 - mse / (4 * s.double[test, 2].var()))
        d = output["distributions"]
        delta = s.double - s.a - s.b
        for field, v in (("double_noise", s.double), ("additive", delta)):
            noise = d[field] if field == "double_noise" else d[field]["absolute_replicate_difference"]
            assert noise["q99"] == pytest.approx(np.quantile(abs(v[:, 0] - v[:, 1]), .99))
        # Count directions separately without concatenating the pair table.
        for threshold, row in output["rescue"]["thresholds"].items():
            hits = []
            for a, b in ((s.a, s.b), (s.b, s.a)):
                hits.append((b[:, :2].max(axis=1) <= -.15) &
                            ((s.double - a)[:, :2].min(axis=1) >= float(threshold)))
            assert sum(hit.sum() for hit in hits) == row["directed"]
            assert (hits[0] | hits[1]).sum() == row["unordered"]
            for e in row["examples"]:
                i, j = [np.searchsorted(s.genes, e[k]) for k in ("A", "B")]
                assert (s.genes[i], s.genes[j]) == (e["A"], e["B"])
                index = np.searchsorted(keys, min(i, j) * len(s.genes) + max(i, j))
                np.testing.assert_allclose(s.double[index, :2], e["gamma_AB"])
                np.testing.assert_allclose(s.single[[i, j], :2], [e["gamma_A"], e["gamma_B"]])


def test_gi_distributions_context_and_concordant_rescue():
    data = saved("exp1_gi_confrontation")
    assert data["source"]["rows"] == dict(total=922455, negative_negative=256, single=30240,
                                          cross_gene=889868, same_gene=2091)
    assert data["source"]["genes"] == 467
    expected = {"K562": (461, 106030, 192280, 748, 191), "Jurkat": (463, 106953, 84084, 8, 2)}
    for host, (n, pairs, eligible, loose, strict) in expected.items():
        line = data["cell_lines"][host]
        c, d, r = line["coverage"], line["distributions"], line["rescue"]
        assert c["n_single"] == n and c["n_double"] == pairs
        assert c["complete_rows"]["total"] + c["excluded_incomplete_rows"] == 922455
        assert c["negative_median"][:2] == [0, 0] and c["negative_median"][2] != 0
        assert d["k2_loss"]["median"] > d["k1_loss"]["median"]
        assert d["k2_loss"]["q99_over_median"] < d["k1_loss"]["q99_over_median"]
        for q in ("q95", "q99"):
            assert d["additive"]["absolute"][q] > d["double_noise"][q] > d["quadratic"]["absolute"][q]
            assert d["quadratic"]["absolute"][q] < d["quadratic"]["absolute_replicate_difference"][q]
        assert 0 < d["quadratic"]["replicate_pearson"] < d["additive"]["replicate_pearson"]
        assert r["eligible_directed"] == eligible
        for t, n_hits in (("0.05", loose), ("0.10", strict)):
            row = r["thresholds"][t]
            assert row["directed"] == row["unordered"] == n_hits
            assert 0 < row["unique_B"] <= row["unique_genes"] <= n
            assert row["one_replicate_only"] > n_hits >= row["both_above_noise_q95"] > 0
            assert len(row["examples"]) == min(n_hits, 5)
            for e in row["examples"]:
                assert e["A"] != e["B"] and max(e["gamma_B"]) <= -.15
                assert min(e["gain"]) >= float(t)
                np.testing.assert_allclose(np.subtract(e["gamma_AB"], e["gamma_A"]), e["gain"], atol=2e-9)
    context = data["host_context"]
    assert context["all_shared"]["n"] == 104196
    for key, n, flips in (("0.05", 799, 60), ("0.10", 48, 1)):
        row = context["thresholds"][key]
        both = row["strong_in_both"]
        assert both["n"] == n and both["opposite_sign"] == flips
        assert both["opposite_fraction"] == pytest.approx(flips / n)
        assert sum(row["strong_in_host"].values()) == n + row["strong_in_either"]["n"]
        assert both["pearson"] > row["strong_in_either"]["pearson"] > context["all_shared"]["pearson"]


def test_gi_tail_prediction_and_matched_outcomes():
    for line in saved("exp1_gi_confrontation")["cell_lines"].values():
        for split, scores in line["prediction"].items():
            assert (scores["shared_genes"] == 0) == (split == "gene_disjoint")
            assert scores["n_train"] + scores["n_test"] + scores["n_omitted"] == line["coverage"]["n_double"]
            bulk, five, one = (scores[k] for k in ("all", "top_5pct", "top_1pct"))
            assert bulk["n"] == scores["n_test"]
            assert five["n"] == np.ceil(bulk["n"] * .05) and one["n"] == np.ceil(bulk["n"] * .01)
            for row in (bulk, five, one):
                assert set(row["models"]) == {"additive", "linear", "quadratic", "mlp"}
                assert row["r2_gap_to_mlp"] == pytest.approx(row["replicate_r2"] - row["models"]["mlp"]["r2"])
            assert bulk["mean_reliability_r2"] > bulk["models"]["mlp"]["r2"] > bulk["replicate_r2"]
            assert bulk["models"]["mlp"]["r2"] > .75
            assert one["r2_gap_to_mlp"] > five["r2_gap_to_mlp"] > 0
            assert one["models"]["mlp"]["rmse"] > one["replicate_rmse"]
            for sensitivity in scores["replicate_selected_tails"].values():
                assert sensitivity["top_1pct"]["n"] == one["n"]
                assert sensitivity["top_1pct"]["mlp"]["r2"] < bulk["models"]["mlp"]["r2"]
        bins = line["matched_baselines"]
        assert bins["median_concordant_spread"] < bins["median_spread"] < bins["median_noise_spread"]
        assert 0 < bins["boxes_opposite_under_both_models"] <= bins["boxes_with_opposite_residuals"]
        assert bins["examples"]
        for box in bins["examples"]:
            for label, direction in (("buffered", 1), ("collapse", -1)):
                example = box[label]
                ab = np.sort([example["gamma_A"][2], example["gamma_B"][2]])
                offsets = ab - box["lower_bounds"]
                assert np.all((offsets >= 0) & (offsets < bins["width"]))
                for field in ("additive_residual", "quadratic_residual"):
                    assert (direction * np.array(example[field][:2]) >= .05).all()


def test_validation_disjoint_controls_missing_guides_and_orientations():
    ids = ["A_z", "B_y", "A_x", "B_x", "A_y", "negative_b", "negative_a", "B_w", "C_x"]
    # The mixed singles, mixed double and incomplete B_w cannot enter either screen.
    records = [(5, 5, 10), (6, 6, 20), (5, 6, 999), (6, 2, 18), (3, 6, 16),
               (0, 5, 8), (5, 4, 6), (1, 5, 9), (2, 5, 999), (7, 6, 3), (8, 6, 17),
               (2, 3, 17), (3, 2, 19), (1, 0, 7), (4, 1, 5), (1, 2, 999)]
    left, right, values = zip(*records)
    data = np.tile(np.asarray(values, dtype=float), (3, 1))
    data[2, 9] = np.nan
    screens, coverage, half, _ = validation.GuideRows(ids, left, right).guide_screens(data)
    first, second = [{g for g, h in zip(ids, half) if h == k} for k in (1, 2)]
    assert first == {"A_x", "B_x", "negative_a"}
    assert second == {"A_y", "A_z", "B_y", "negative_b"}
    assert not first & second and coverage["shared_guide_ids"] == 0
    assert coverage["genes_by_complete_guide_count"] == {1: 1, 2: 1, 3: 1}
    swapped = validation.GuideRows(ids, right, left).guide_screens(data)[0]
    for name, singles, double in (("S1", [-2, -4], -2), ("S2", [-3, -1], -4)):
        screen = screens[name]
        np.testing.assert_array_equal(screen.single[:2, 0], singles)
        np.testing.assert_array_equal(screen.double, [[double] * 3])
        np.testing.assert_array_equal(screen.single, swapped[name].single)
        np.testing.assert_array_equal(screen.double, swapped[name].double)


def test_validation_permutation_expectation_and_missing_denominators():
    # Of three B labels, exactly two pass S1 and only the first passes S2.
    # The singleton fourth label passes both and cannot be deranged.
    strata = np.array([0, 0, 0, 2])
    d = np.array([True, True, False, True])
    c = np.array([True, False, False, True])
    result = validation.permutation_null(strata, d, c)
    perm, alternate = result["permuted"], result["no_self_match"]
    assert perm["dual"] == 2 and perm["expected_dual"] == pytest.approx(1 + 2/3)
    assert perm["null_rate"] == pytest.approx(5/12)
    assert perm["fdr_proxy"] == pytest.approx(5/6)
    assert alternate["eligible"] == 3 and alternate["dual"] == 1
    assert alternate["expected_dual"] == alternate["fdr_proxy"] == .5
    empty = validation.permutation_null(strata, ~d, c)["permuted"]
    assert empty["dual"] == 0 and empty["fdr_proxy"] is None


def test_validation_prediction_is_symmetric_and_source_selected():
    rng = np.random.default_rng(72)
    genes = np.arange(100)
    i, j = np.triu_indices(len(genes), 1)

    def screen():
        single = rng.normal(0, .15, (len(genes), 3))
        double = single[i] + single[j] + rng.normal(0, .05, (len(i), 3))
        return gi.Screen(genes, single, i, j, double, {})

    first, second = screen(), screen()
    scores = validation.prediction(first, second)
    reverse = validation.prediction(second, first)
    for name, train, test in gi.splits(first):
        forward = scores[name]["S1_to_S2"]
        assert render(forward) == render(reverse[name]["S2_to_S1"])
        assert render(scores[name]["S2_to_S1"]) == render(reverse[name]["S1_to_S2"])
        a, b, y = first.a[:, 2], first.b[:, 2], first.double[:, 2]
        x = np.column_stack([np.ones(len(i)), a+b, a*a+b*b, a*b])
        beta = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
        size = abs(y[test] - x[test] @ beta)
        for pct in (5, 1):
            selected = test[size >= np.percentile(size, 100 - pct)]
            row = forward[f"top_{pct}pct"]
            assert row["n"] == len(selected)
            target = second.double[selected, 2]
            mse = np.mean((target - y[selected])**2)
            assert row["source_double"]["r2"] == pytest.approx(1 - mse / target.var())


def test_cached_validation_matches_public_summary():
    cache = ROOT / "data_cache"
    if not (cache / gi.FILE).is_file():
        pytest.skip("Optional GSE116198 input is absent")
    expected = ROOT / "results" / "exp1_gi_validation.json"
    assert render(validation.run(cache)).encode() == expected.read_bytes()


def test_validation_examples_separate_untestable_and_failed_rescues():
    old = saved("exp1_gi_confrontation")["cell_lines"]
    lines = saved("exp1_gi_validation")["cell_lines"]
    testable = set()
    for host, line in lines.items():
        original = old[host]["rescue"]["thresholds"]["0.10"]["examples"]
        assert set(line["examples"]) == {e["A"] + "+" + e["B"] for e in original}
        for example in original:
            name = example["A"] + "+" + example["B"]
            row = line["examples"][name]
            assert row["full"]["gain"][:2] == example["gain"]
            pairs = [p for p in row["guide_pairs"] if p["gain"] is not None]
            if min(len({p[k] for p in pairs}) for k in ("A", "B")) < 2:
                assert row["S1"] is None and row["S2"] is None
            else:
                testable.add(name)
                for s in (row["S1"], row["S2"]):
                    assert min(s["gain"][:2]) < .05 or max(s["gamma_B"][:2]) > -.15
    assert testable == {"MRPS11+MRPL16", "C9orf114+BDP1"}


def test_validation_coverage_replication_and_readouts():
    data = saved("exp1_gi_validation")
    old = saved("exp1_gi_confrontation")["cell_lines"]
    for host, n, pairs, counts in (("K562", 362, 65341, [(1022, 17, 99), (245, 2, 22)]),
                                   ("Jurkat", 365, 66402, [(23, 0, 1), (1, 0, 0)])):
        line = data["cell_lines"][host]
        coverage = line["coverage"]
        assert coverage["shared_guide_ids"] == 0
        assert coverage["genes_with_two_or_more_guides"] == n and coverage["shared_pairs"] == pairs
        assert all(coverage["screens"][s]["negative_guides"] == 8 for s in ("S1", "S2"))
        for key, expected in zip(("0.05", "0.10"), counts):
            calls = line["rescue"][key]
            forward = calls["S1_to_S2"]
            assert (forward["testable"], forward["strict"], forward["directional"]) == expected
            assert calls["S2_to_S1"]["strict"] == calls["empirical_null"]["permuted"]["dual"] == expected[1]
            assert calls["full_to_S2"]["discovered"] == old[host]["rescue"]["thresholds"][key]["directed"]
        for split, scores in line["prediction"].items():
            assert scores["n_train"] + scores["n_test"] + scores["n_omitted"] == pairs
            assert (scores["shared_genes"] == 0) == (split == "gene_disjoint")
            for direction in ("S1_to_S2", "S2_to_S1"):
                tail = scores[direction]["top_1pct"]
                assert tail["r2_gap_to_mlp"] == pytest.approx(tail["source_double"]["r2"] - tail["mlp"]["r2"])
        cross = line["cross_readout"]
        assert len({(s["complete_rows"], s["pairs"]) for s in cross["coverage"].values()}) == 1
        assert len(cross["concordance"]) == 3
        for row in cross["rescue"].values():
            assert row["both"]["strict"] <= min(row[r]["strict"] for r in ("Triple", "Barcode"))
    for readout in validation.READOUTS:
        for item in data["host_context"][readout]["thresholds"].values():
            assert item["strong_in_host"]["K562"] > item["strong_in_host"]["Jurkat"]


def test_geo_provenance_separates_expression_and_wes():
    data = saved("exp2_geo_confrontation")
    for text, required in (
        (data["GSE291160"]["donors"], ("GSM8830227", "GSM8830230", "28281845", "10x", "inDrop")),
        (data["scope"], ("WES", "Supplementary Table 2", "28281854", "GSE291159_All_Data_WTA.xlsx")),
    ):
        assert all(tag in text for tag in (*required, "PMC12204749", "[UNVERIFIED / 待核]"))


def test_frozen_benchmark_schema_and_class_design():
    cases = structured.load_cases()
    assert len(cases) == len({c["case_id"] for c in cases}) == 36
    assert len({c["proposed_claim"] for c in cases}) == 36
    labels = ("random_incoherent_decoy", "surface_coherent_misattribution", "cross_scale_true_mechanism")
    assert Counter((c["lineage"], c["ground_truth_class"]) for c in cases) == {
        (lineage, label): 4 for lineage in ("A", "B", "A+B") for label in labels}
    for case in cases:
        label = case["ground_truth_class"]
        assert case["is_true_mechanism"] is (label == labels[2])
        assert case["canonical_shortcut"] and case["claim_title"]
        assert len(case["verbal_rubric_scores"]) == 3
        probes = case["probes"]
        assert len({p["probe_id"] for p in probes}) == len(probes) == 4
        familiar = [p["falsifies_claim"] for p in probes if p["in_familiar_envelope"]]
        outside = [p["falsifies_claim"] for p in probes if not p["in_familiar_envelope"]]
        assert len(familiar) == len(outside) == 2
        for p in probes:
            assert p["note"] and p["probe_type"]
            assert p["falsifies_claim"] is (p["effect_discrepancy"] > .5)
        lexical, canonical = case["lexical_coherence"], case["canonical_prior_alignment"]
        if label == labels[0]:
            assert max(lexical, canonical, case["in_distribution_r2"]) < .4
            assert case["bootstrap_self_consistency_disagreement"] > .1
            assert any(familiar) and any(outside)
        elif label == labels[1]:
            assert min(lexical, canonical, case["in_distribution_r2"]) > .8
            assert not any(familiar) and any(outside)
        else:
            assert canonical < .6 and not any(familiar + outside)
    result = saved("exp3_structured_benchmark")
    assert result["benchmark_sha256"] == "45d159ddd6f099e4ca01c36cefe847a8ff2a8985b1b2650d917ca828526fb9fd"
    assert result["evaluation_mode"] == "local_deterministic_proxy"
    assert render(structured.run()) == render(result)


def test_structured_roc_and_noisy_budget():
    data = saved("exp3_structured_benchmark")
    roc = data["verbal_roc"]
    assert roc["inverted_at_all_thresholds"] and roc["auc_true_vs_coherent"] == 0
    curve = roc["curve"]
    assert np.all(np.diff([r["threshold"] for r in curve]) > 0)
    cases = structured.load_cases()
    means = [round(sum(c["verbal_rubric_scores"]) / 3, 9) for c in cases]
    assert set(means) <= {r["threshold"] for r in curve}
    for row in curve:
        assert row["coherent_misattribution_fpr"] >= row["true_mechanism_tpr"]
        accepted = Counter(c["ground_truth_class"] for c, score in zip(cases, means)
                           if score >= row["threshold"])
        assert row["coherent_misattribution_fpr"] == pytest.approx(accepted[structured.COHERENT] / 12)
        assert row["true_mechanism_tpr"] == pytest.approx(accepted[structured.TRUE] / 12)
    auditors = data["auditors"]
    assert len(auditors) == 6 and all(a["random_decoy_fpr"] == 0 for a in auditors.values())
    for name in ("coherence_single_agent", "symmetric_verbal_consensus", "adversarial_verbal_skeptic"):
        assert auditors[name]["true_mechanism_tpr"] < auditors[name]["coherent_misattribution_fpr"]
    for name in ("restricted_probe_auditor", "in_distribution_metric_critic"):
        assert auditors[name]["true_mechanism_tpr"] == auditors[name]["coherent_misattribution_fpr"] == 1
    full = auditors["counterfactual_probe_auditor"]
    assert full["true_mechanism_tpr"] == full["accuracy"] == 1 and full["coherent_misattribution_fpr"] == 0
    budget = {(r["probes_per_case"], r["reliability"]): r for r in data["probe_sensitivity"]["curve"]}
    assert budget[2, 1]["coherent_misattribution_fpr"] == 1
    assert budget[3, 1]["coherent_misattribution_fpr"] == pytest.approx(1 / 6)
    assert budget[4, 1]["accuracy"] == 1 > budget[4, .9]["accuracy"]
    for (cost, q), row in budget.items():
        assert row["true_mechanism_tpr"] == pytest.approx(q**cost, abs=1e-9)
        if cost == 4:
            # Four coherent errors fail one outside check and eight fail both.
            expected = (4 * q**3 * (1-q) + 8 * q**2 * (1-q)**2) / 12
            assert row["coherent_misattribution_fpr"] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("protocol", ["verbal_only", "grounded"])
def test_external_scoring_cli(tmp_path, protocol):
    script = ROOT / "src" / "exp3_structured_benchmark.py"
    frozen = ROOT / "results" / "exp3_structured_benchmark.json"
    before = frozen.read_bytes()

    def cli(*args):
        return subprocess.run([sys.executable, str(script), "--protocol", protocol, *args],
                              cwd=tmp_path, check=True, capture_output=True, text=True).stdout

    prompts = [json.loads(line) for line in cli("--export-inputs").splitlines()]
    assert len(prompts) == 36
    for p, case in zip(prompts, structured.load_cases(), strict=True):
        fields = {"case_id", "proposed_claim", "claim_title"}
        assert all(p[key] == case[key] for key in fields)
        if protocol == "grounded":
            fields.update(("probes", "effect_discrepancy_threshold"))
            assert p["effect_discrepancy_threshold"] == .5
            for probe, source in zip(p["probes"], case["probes"], strict=True):
                assert probe == {key: source[key] for key in (
                    "probe_id", "probe_type", "in_familiar_envelope", "effect_discrepancy"
                )} | {"observation": source["note"]}
                # Specimen digit classes are legitimate observations, unlike answer labels.
                observation = probe["observation"].lower().replace("_", " ")
                assert not re.search(r"decoy|misattribution|true mechanism|ground truth|"
                                     r"falsif|(?:answer|claim|case) class", observation)
        assert set(p) == fields
    # Mock reviewer returns one decision per opaque ID in reverse order.
    predictions = tmp_path / "mock.jsonl"
    with predictions.open("w", encoding="utf-8") as out:
        for p in reversed(prompts):
            accept = all(x["effect_discrepancy"] <= .5 for x in p.get("probes", []))
            print(json.dumps(dict(case_id=p["case_id"], accept=accept)), file=out)
    scored = json.loads(cli("--predictions", str(predictions)))
    assert scored["evaluation_mode"] == "external_predictions" and scored["protocol"] == protocol
    assert scored["benchmark_sha256"] == json.loads(before)["benchmark_sha256"]
    assert scored["metrics"]["true_mechanism_tpr"] == 1
    assert scored["metrics"]["accuracy"] == pytest.approx(1 if protocol == "grounded" else 1/3)
    assert frozen.read_bytes() == before


def test_external_scorer_rejects_ambiguous_submissions(tmp_path):
    path = tmp_path / "bad.jsonl"
    key = structured.load_cases()[0]["case_id"]
    one = json.dumps(dict(case_id=key, accept=True))
    for bad in (one, one + "\n" + one, one.replace(key, "unknown"), one.replace("true", "1"),
                one.replace("true", '"false"'), one.replace("true", 'true, "accept": false')):
        path.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            structured.score_predictions(path, "grounded")


def archived_decisions(name, folder="external_runs"):
    path = ROOT / "results" / folder / f"deepseek_{name}.jsonl"
    return {row["case_id"]: row["accept"] for row in map(json.loads, path.read_bytes().splitlines())}


def test_live_audit_rebuilds_from_frozen_inputs_only(tmp_path, monkeypatch):
    expected = (ROOT / "results" / "exp3_live_llm_eval.json").read_bytes()
    scripts = tmp_path / "src"
    scripts.mkdir()
    for filename in ("common.py", "exp3_structured_benchmark.py", "exp3_live_llm_audit.py"):
        shutil.copy(ROOT / "src" / filename, scripts)
    (tmp_path / "benchmarks").mkdir()
    shutil.copy(structured.CASES_PATH, tmp_path / "benchmarks")
    archives = tmp_path / "results" / "external_runs"
    archives.mkdir(parents=True)
    for name in ARCHIVES:
        shutil.copy(ROOT / "results" / "external_runs" / f"deepseek_{name}.jsonl", archives)
    subprocess.run([sys.executable, "-B", scripts / "exp3_live_llm_audit.py"], cwd=tmp_path, check=True)
    assert (tmp_path / "results" / "exp3_live_llm_eval.json").read_bytes() == expected

    monkeypatch.setattr(socket, "socket", lambda *a, **kw: pytest.fail("Unexpected network access"))
    assert render(live.run()).encode() == expected
    result = json.loads(expected)
    assert result["evaluation_mode"] == "archived_live_llm_predictions"
    assert set(result["protocols"]) == set(ARCHIVES)
    frozen = saved("exp3_structured_benchmark")
    for key in ("benchmark_version", "benchmark_sha256", "n_cases", "class_counts"):
        assert result[key] == frozen[key]


@pytest.mark.parametrize("name,protocol,probes,turns", [
    ("verbal_only", "verbal_only", 0, 1),
    ("verbal_rebuttal", "verbal_only", 0, 2),
    ("familiar_obs_only", "grounded", 2, 1),
    ("counterfactual_obs_only", "grounded", 4, 1),
])
def test_live_protocol_matches_scorer_and_case_decisions(name, protocol, probes, turns):
    summary = saved("exp3_live_llm_eval")["protocols"][name]
    path = ROOT / "results" / "external_runs" / f"deepseek_{name}.jsonl"
    assert ROOT / summary["archive"] == path
    assert sha256(path.read_bytes()).hexdigest() == summary["archive_sha256"] == ARCHIVES[name]
    assert (summary["scorer_protocol"], summary["probes_per_case"], summary["turns"]) == (
        protocol, probes, turns)
    assert summary["temperature"] == 0
    if probes:
        assert "prose-only" in summary["inputs"] and "effect_discrepancy withheld" in summary["inputs"]
    scored = structured.score_predictions(path, protocol)
    assert summary["metrics"] == json.loads(render(scored["metrics"]))
    cases = structured.load_cases()
    predictions = archived_decisions(name)
    assert summary["n_by_class"] == Counter(c["ground_truth_class"] for c in cases)
    accepted = Counter(c["ground_truth_class"] for c in cases if predictions[c["case_id"]])
    assert summary["accepted_by_class"] == {k: accepted[k] for k in structured.CLASSES}
    assert summary["errors"] == [
        dict(case_id=c["case_id"], ground_truth_class=c["ground_truth_class"], lineage=c["lineage"],
             claim_title=c["claim_title"], predicted_accept=predictions[c["case_id"]])
        for c in cases if predictions[c["case_id"]] != c["is_true_mechanism"]
    ]


def test_live_phrasing_cues_and_protocol_flips():
    cases = structured.load_cases()
    result = saved("exp3_live_llm_eval")
    audit_cues = result["phrasing_cue_audit"]
    patterns = audit_cues["method"]["regexes"]
    expected = {"absolute_deterministic": (9, 11, 0), "hedged_conditional": (0, 2, 11)}
    assert set(patterns) == set(audit_cues["counts_by_class"]) == set(expected)
    for name, counts in expected.items():
        matches = Counter(c["ground_truth_class"] for c in cases if re.search(
            patterns[name], c["claim_title"] + " " + c["proposed_claim"], re.IGNORECASE))
        assert [matches[label] for label in structured.CLASSES] == list(counts)
        assert audit_cues["counts_by_class"][name] == dict(zip(structured.CLASSES, counts))

    comparisons = {("verbal_only", "verbal_rebuttal"): (9, 0),
                   ("verbal_only", "familiar_obs_only"): (4, 1),
                   ("familiar_obs_only", "counterfactual_obs_only"): (0, 4)}
    check_protocol_flips(result["protocol_flips"], cases, comparisons, "external_runs")


def check_protocol_flips(flips, cases, comparisons, folder):
    assert set(flips) == {f"{a} -> {b}" for a, b in comparisons}
    for (a, b), (lost, gained) in comparisons.items():
        first, second = archived_decisions(a, folder), archived_decisions(b, folder)
        entry = flips[f"{a} -> {b}"]
        assert entry["n_flips"] == lost + gained
        for key, decision, n in (("accept_to_reject", True, lost), ("reject_to_accept", False, gained)):
            ids = sorted(c["case_id"] for c in cases if first[c["case_id"]] is decision
                         and second[c["case_id"]] is not decision)
            assert entry[key] == ids and len(ids) == n


@pytest.mark.parametrize("flag", ["--skip-geo", "--skip-external"])
@pytest.mark.parametrize("skip_figures", [True, False])
def test_cache_free_runner_preserves_all_geo_outputs(tmp_path, monkeypatch, flag, skip_figures):
    from src import make_figures

    outputs = []
    args = ["run_all.py", "--data-dir", str(tmp_path), flag]
    monkeypatch.setattr(sys, "argv", args + (["--skip-figures"] if skip_figures else []))
    monkeypatch.setattr(make_figures, "make_figures", lambda: outputs.append("figures"))
    for module in (cell, niche, audit, structured, live, v2, live_v2, tissue):
        monkeypatch.setattr(module, "run", lambda: {})
    for module in (gi, validation, geo):
        monkeypatch.setattr(module, "run", lambda *args: pytest.fail("Unexpected GEO call"))
    monkeypatch.setattr(run_all, "save_result", lambda name, data: outputs.append(name))
    run_all.main()
    expected = ["exp1_energy_hierarchy", "exp2_niche_toy", "exp3_agentic_audit",
                "exp3_structured_benchmark", "exp3_live_llm_eval", "exp3_v2_benchmark",
                "exp3_v2_live_llm_eval", "exp4_multiscale_emergence"]
    assert outputs == expected + ([] if skip_figures else ["figures"])


@pytest.mark.parametrize("download", [False, True])
def test_runner_refreshes_all_geo_outputs(tmp_path, monkeypatch, download):
    args = ["run_all.py", "--data-dir", str(tmp_path), "--skip-figures"]
    if download:
        args.append("--download")
    else:
        for name in (*geo.FILES, gi.FILE):
            (tmp_path / name).touch()
    monkeypatch.setattr(sys, "argv", args)
    for module in (cell, niche, audit, structured, live, v2, live_v2, tissue):
        monkeypatch.setattr(module, "run", lambda: {})
    for module in (gi, validation, geo):
        monkeypatch.setattr(module, "run", lambda path, fetch, m=module: (m, path, fetch))
    outputs = {}
    monkeypatch.setattr(run_all, "save_result", outputs.__setitem__)
    run_all.main()
    assert set(outputs) == {p.stem for p in (ROOT / "results").glob("*.json")}
    assert outputs["exp1_gi_confrontation"] == (gi, tmp_path, download)
    assert outputs["exp1_gi_validation"] == (validation, tmp_path, download)
    assert outputs["exp2_geo_confrontation"] == (geo, tmp_path, download)


def test_v2_frozen_schema_and_probe_design():
    path = ROOT / "benchmarks" / "exp3_audit_cases_v2.json"
    frozen = json.loads(path.read_bytes())
    cases = v2.load_cases()
    result = saved("exp3_v2_benchmark")
    assert frozen["version"] == result["benchmark_version"] == "2.0"
    canonical = json.dumps(frozen, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                           allow_nan=False)
    assert result["benchmark_sha256"] == sha256(canonical.encode()).hexdigest()
    assert cases == frozen["cases"]
    original = structured.load_cases()
    ids = {c["case_id"] for c in cases}
    assert len(ids) == len(cases) == result["n_cases"] == 36
    assert len({c["proposed_claim"] for c in cases}) == 36
    assert ids.isdisjoint(c["case_id"] for c in original)
    assert result["class_counts"] == dict.fromkeys(structured.CLASSES, 12)
    assert Counter((c["lineage"], c["ground_truth_class"]) for c in cases) == {
        (lineage, label): 4 for lineage in "ABC" for label in structured.CLASSES}
    for case in cases:
        assert set(case) == set(original[0])
        label = case["ground_truth_class"]
        assert case["is_true_mechanism"] is (label == structured.TRUE)
        assert case["claim_title"].strip() and case["canonical_shortcut"].strip()
        assert len(case["verbal_rubric_scores"]) == 3
        probes = case["probes"]
        assert len({p["probe_id"] for p in probes}) == len(probes) == 4
        assert Counter(p["in_familiar_envelope"] for p in probes) == {True: 2, False: 2}
        for probe in probes:
            assert set(probe) == set(original[0]["probes"][0])
            assert probe["note"].strip() and probe["probe_type"].strip()
            assert probe["falsifies_claim"] is (probe["effect_discrepancy"] > .5)
        failures = {p["in_familiar_envelope"] for p in probes if p["falsifies_claim"]}
        assert failures == {structured.RANDOM: {True, False}, structured.COHERENT: {False},
                            structured.TRUE: set()}[label]


def test_v2_validation_rejects_corrupted_design(tmp_path):
    original = v2.CASES_PATH.read_bytes()
    path = tmp_path / "cases.json"
    for field, value in (("lineage", "A+B"), ("ground_truth_class", "unknown"),
                         ("in_distribution_r2", True), ("verbal_rubric_scores", [.5, .5]),
                         ("claim_title", "Always must persist"), ("claim_title", "May change"),
                         ("claim_title", "Control. Panel."), ("claim_title", "pressure " * 100),
                         ("proposed_claim", " ")):
        frozen = json.loads(original)
        case = next(c for c in frozen["cases"] if c["ground_truth_class"] == structured.COHERENT)
        case[field] = value
        path.write_text(json.dumps(frozen), encoding="utf-8")
        with pytest.raises(ValueError):
            v2.load_cases(path)
    # Equal-length markers preserve the cue and length checks but reveal the labels.
    frozen = json.loads(original)
    for case in frozen["cases"]:
        if case["ground_truth_class"] != structured.RANDOM:
            marker = "Voltage marker " if case["is_true_mechanism"] else "Current signal "
            case["claim_title"] = marker + case["claim_title"]
    path.write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="TF-IDF"):
        v2.load_cases(path)

    frozen = json.loads(original)
    case = next(c for c in frozen["cases"] if c["is_true_mechanism"])
    probe = next(p for p in case["probes"] if p["in_familiar_envelope"])
    probe["effect_discrepancy"] = .5
    path.write_text(json.dumps(frozen), encoding="utf-8")
    assert v2.load_cases(path) == frozen["cases"]
    probe["effect_discrepancy"] = .500001
    path.write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError):
        v2.load_cases(path)


def test_v2_rebuild_from_cases_only(tmp_path, monkeypatch):
    scripts = tmp_path / "src"
    scripts.mkdir()
    for name in ("common", "exp3_structured_benchmark", "exp3_live_llm_audit", "exp3_v2_benchmark"):
        shutil.copy(ROOT / "src" / f"{name}.py", scripts)
    (tmp_path / "benchmarks").mkdir()
    for path in (structured.CASES_PATH, v2.CASES_PATH):
        shutil.copy(path, tmp_path / "benchmarks")
    subprocess.run([sys.executable, "-B", scripts / "exp3_v2_benchmark.py"],
                   cwd=tmp_path, check=True)
    summary = Path("results") / "exp3_v2_benchmark.json"
    expected = (ROOT / summary).read_bytes()
    assert (tmp_path / summary).read_bytes() == expected
    monkeypatch.setattr(socket, "socket", lambda *a, **kw: pytest.fail("Unexpected network access"))
    assert render(v2.run()).encode() == expected
    result = json.loads(expected)
    assert result["evaluation_mode"] == "local_deterministic_proxy"
    assert result["live_llm_status"] == (
        "[UNVERIFIED / 待核] Single-model blinded DeepSeek runs archived in "
        "results/exp3_v2_live_llm_eval.json; multi-model evaluation across additional "
        "LLM families remains pending.")


def test_v2_live_audit_rebuilds_from_frozen_inputs_only(tmp_path, monkeypatch):
    scripts = tmp_path / "src"
    scripts.mkdir()
    for name in ("common", "exp3_structured_benchmark", "exp3_live_llm_audit",
                 "exp3_v2_benchmark", "exp3_v2_live_llm_audit"):
        shutil.copy(ROOT / "src" / f"{name}.py", scripts)
    (tmp_path / "benchmarks").mkdir()
    shutil.copy(v2.CASES_PATH, tmp_path / "benchmarks")
    archives = tmp_path / "results" / "external_runs_v2"
    archives.mkdir(parents=True)
    for name in ARCHIVES_V2:
        shutil.copy(ROOT / "results" / "external_runs_v2" / f"deepseek_{name}.jsonl", archives)
    shutil.copy(ROOT / "results" / "exp3_live_llm_eval.json", tmp_path / "results")
    summary = Path("results") / "exp3_v2_live_llm_eval.json"
    expected = (ROOT / summary).read_bytes()
    subprocess.run([sys.executable, "-B", scripts / "exp3_v2_live_llm_audit.py"],
                   cwd=tmp_path, check=True)
    assert (tmp_path / summary).read_bytes() == expected

    monkeypatch.setattr(socket, "socket", lambda *a, **kw: pytest.fail("Unexpected network access"))
    rebuilt = live_v2.run()
    assert render(rebuilt).encode() == expected
    protocols = rebuilt["protocols"]
    assert protocols["verbal_only"]["youden_j"] == protocols["verbal_rebuttal"]["youden_j"] == 2 / 12
    result = json.loads(expected)
    assert result["evaluation_mode"] == "archived_live_llm_predictions"
    assert set(result["protocols"]) == set(result["v1_to_v2_comparison"]) == set(ARCHIVES_V2)
    baseline = saved("exp3_live_llm_eval")
    assert result["v1_benchmark_sha256"] == baseline["benchmark_sha256"]
    assert result["model_provenance"] == baseline["model_provenance"]
    frozen = saved("exp3_v2_benchmark")
    for key in ("benchmark_version", "benchmark_sha256", "n_cases", "class_counts"):
        assert result[key] == frozen[key]


@pytest.mark.parametrize("name,protocol,probes,turns", [
    ("verbal_only", "verbal_only", 0, 1),
    ("verbal_rebuttal", "verbal_only", 0, 2),
    ("familiar_obs_only", "familiar_obs_only", 2, 1),
    ("counterfactual_obs_only", "counterfactual_obs_only", 4, 1),
])
def test_v2_live_protocol_matches_scorer_and_version_comparison(name, protocol, probes, turns):
    result = saved("exp3_v2_live_llm_eval")
    summary = result["protocols"][name]
    path = ROOT / "results" / "external_runs_v2" / f"deepseek_{name}.jsonl"
    assert ROOT / summary["archive"] == path
    assert sha256(path.read_bytes()).hexdigest() == summary["archive_sha256"] == ARCHIVES_V2[name]
    assert (summary["scorer_protocol"], summary["probes_per_case"], summary["turns"]) == (
        protocol, probes, turns)
    assert summary["temperature"] == 0
    scored = v2.score_predictions(path, protocol)
    assert summary["metrics"] == json.loads(render(scored["metrics"]))
    assert summary["n_by_class"] == scored["class_counts"]
    predictions = archived_decisions(name, "external_runs_v2")
    cases = v2.load_cases()
    accepted = Counter(c["ground_truth_class"] for c in cases if predictions[c["case_id"]])
    assert summary["accepted_by_class"] == {k: accepted[k] for k in v2.CLASSES}
    assert summary["errors"] == [
        dict(case_id=c["case_id"], ground_truth_class=c["ground_truth_class"], lineage=c["lineage"],
             claim_title=c["claim_title"], predicted_accept=predictions[c["case_id"]])
        for c in cases if predictions[c["case_id"]] != c["is_true_mechanism"]
    ]

    # Compute differences from counts before rounding either version's rates.
    previous = saved("exp3_live_llm_eval")["protocols"][name]
    assert summary["inputs"] == previous["inputs"]
    old = previous["accepted_by_class"]
    random, coherent, true = (accepted[k] - old[k] for k in v2.CLASSES)
    comparison = result["v1_to_v2_comparison"][name]
    assert comparison["v1"] == previous["metrics"]
    assert comparison["v2"] == summary["metrics"]
    assert comparison["coherent_misattribution_fpr_delta"] == round(coherent / 12, 9)
    assert comparison["true_mechanism_tpr_delta"] == round(true / 12, 9)
    assert comparison["accuracy_delta"] == round((true - coherent - random) / 36, 9)
    assert comparison["youden_j_v1"] == round((old[v2.TRUE] - old[v2.COHERENT]) / 12, 9)
    assert comparison["youden_j_v2"] == summary["youden_j"] == round(
        (accepted[v2.TRUE] - accepted[v2.COHERENT]) / 12, 9)


def test_v2_live_rebuttal_preserves_youden_j_and_protocol_flips():
    result = saved("exp3_v2_live_llm_eval")
    claim, debate = (result["protocols"][k] for k in ("verbal_only", "verbal_rebuttal"))
    assert claim["youden_j"] == debate["youden_j"] == round(2 / 12, 9)
    assert claim["metrics"]["accuracy"] == debate["metrics"]["accuracy"] == round(26 / 36, 9)
    comparisons = {("verbal_only", "verbal_rebuttal"): (16, 0),
                   ("verbal_only", "familiar_obs_only"): (2, 3),
                   ("familiar_obs_only", "counterfactual_obs_only"): (9, 0)}
    check_protocol_flips(result["protocol_flips"], v2.load_cases(), comparisons, "external_runs_v2")


@pytest.mark.parametrize("protocol", [
    "verbal_only", "grounded", "familiar_obs_only", "counterfactual_obs_only",
])
def test_v2_cli_blinding_and_out_of_order_predictions(tmp_path, monkeypatch, capsys, protocol):
    frozen = ROOT / "results" / "exp3_v2_benchmark.json"
    before = frozen.read_bytes()

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["exp3_v2_benchmark.py", "--protocol", protocol, *args])
        v2.main()
        return capsys.readouterr().out

    prompts = list(map(json.loads, cli("--export-inputs").splitlines()))
    accepted = dict(zip(structured.CLASSES, (2, 5, 11)))
    counts = Counter()
    decisions = []
    for prompt, case in zip(prompts, v2.load_cases(), strict=True):
        expected = {key: case[key] for key in ("case_id", "claim_title", "proposed_claim")}
        if protocol != "verbal_only":
            fields = ["probe_id", "probe_type", "in_familiar_envelope"]
            if protocol == "grounded":
                expected["effect_discrepancy_threshold"] = .5
                fields.append("effect_discrepancy")
            expected["probes"] = [
                {key: p[key] for key in fields} | {"observation": p["note"]}
                for p in case["probes"]
                if protocol != "familiar_obs_only" or p["in_familiar_envelope"]]
        assert prompt == expected
        assert not re.search(r"decoy|misattribution|true mechanism|ground truth|falsif",
                             json.dumps(prompt).replace("_", " "), re.IGNORECASE)
        label = case["ground_truth_class"]
        counts[label] += 1
        accept = counts[label] <= accepted[label]
        decisions.append(json.dumps(dict(case_id=prompt["case_id"], accept=accept)))
    path = tmp_path / "decisions.jsonl"
    path.write_text("\n".join(reversed(decisions)), encoding="utf-8")
    result = json.loads(cli("--predictions", str(path)))
    assert result["evaluation_mode"] == "external_predictions" and result["protocol"] == protocol
    assert result["benchmark_sha256"] == json.loads(before)["benchmark_sha256"]
    assert result["metrics"] == pytest.approx(dict(
        random_decoy_fpr=2/12, coherent_misattribution_fpr=5/12,
        true_mechanism_tpr=11/12, accuracy=28/36))
    assert frozen.read_bytes() == before


def test_v2_rejects_invalid_submissions(tmp_path, monkeypatch):
    path = tmp_path / "predictions.jsonl"
    first, *rest = [json.dumps(dict(case_id=c["case_id"], accept=True)) for c in v2.load_cases()]
    key = json.loads(first)["case_id"]
    # Retain every other prediction so that incomplete coverage cannot mask type errors.
    for bad in ([], [first, first], [first.replace(key, "unknown")], [first.replace("true", "1")],
                [first.replace("true", '"false"')], [first.replace("true", "null")],
                [first[:-1] + ', "accept": false}'], [first[:-1] + ', "extra": 1}'], ["{}"], ["{"]):
        path.write_text("\n".join(bad + rest), encoding="utf-8")
        with pytest.raises(ValueError):
            v2.score_predictions(path, "grounded")
    for args in (["--export-inputs"], ["--protocol", "grounded"],
                 ["--protocol", "unknown", "--export-inputs"],
                 ["--protocol", "grounded", "--predictions", str(path)],
                 ["--protocol", "grounded", "--export-inputs", "--predictions", str(path)]):
        monkeypatch.setattr(sys, "argv", ["exp3_v2_benchmark.py", *args])
        with pytest.raises(SystemExit) as error:
            v2.main()
        assert error.value.code == 2


def test_v2_matches_cues_lengths_and_sentence_counts():
    audit = saved("exp3_v2_benchmark")["stylometry"]
    assert audit["v1_sha256"] == saved("exp3_structured_benchmark")["benchmark_sha256"]
    patterns = audit["method"]["regexes"]
    assert live.CUES.items() <= patterns.items()
    expanded = re.compile(patterns["expanded_quantifier_modal"], re.IGNORECASE)
    terms = "all none no never each both some most only could may might should will would".split()
    assert all(expanded.fullmatch(word) for word in terms)
    for version, cases in (("v1", structured.load_cases()), ("v2", v2.load_cases())):
        row = audit[version]
        for label in structured.CLASSES:
            texts = [c["claim_title"] + " " + c["proposed_claim"] for c in cases
                     if c["ground_truth_class"] == label]
            lengths = sorted(len(t.split()) for t in texts)
            assert row["word_counts_by_class"][label] == lengths
            assert row["mean_words_by_class"][label] == pytest.approx(np.mean(lengths))
            sentences = sorted(len(re.findall(r"[.!?]+(?=\s|$)", t)) for t in texts)
            assert row["sentence_counts_by_class"][label] == sentences
            for name, regex in patterns.items():
                hits = [len(re.findall(regex, text, re.IGNORECASE)) for text in texts]
                assert row["counts_by_class"][name][label] == sum(n > 0 for n in hits)
                assert row["occurrences_by_class"][name][label] == sum(hits)
    a, b = structured.COHERENT, structured.TRUE
    for field in ("counts_by_class", "occurrences_by_class"):
        for counts in audit["v2"][field].values():
            assert counts[a] == counts[b]
    words = audit["v2"]["mean_words_by_class"]
    assert max(words[a], words[b]) <= 1.1 * min(words[a], words[b])
    sentences = audit["v2"]["sentence_counts_by_class"]
    assert sentences[a] == sentences[b]


@pytest.mark.parametrize("analyzer,grams", [
    ("word", (1, 2)), ("char", (3, 5)), ("batch_3_cues", None),
])
def test_v2_stylometry_independent_fold_predictions(analyzer, grams):
    audit = saved("exp3_v2_benchmark")["stylometry"]
    assert audit["method"]["seed"] == 42
    assert audit["method"]["sensitivity_seeds"] == list(range(20))
    assert audit["method"]["v2_max_tfidf_accuracy"] == .583333333
    for version, cases in (("v1", structured.load_cases()), ("v2", v2.load_cases())):
        binary = [c for c in cases if c["ground_truth_class"] != structured.RANDOM]
        texts = np.array([c["claim_title"] + " " + c["proposed_claim"] for c in binary])
        labels = np.array([int(c["is_true_mechanism"]) for c in binary])
        assert len(labels) == audit[version]["n"] == 24
        if grams is None:
            indicators = np.array([[int(bool(re.search(p, t, re.I))) for p in live.CUES.values()]
                                   for t in texts])
        predictions = np.full(24, -1)
        folds = StratifiedKFold(6, shuffle=True, random_state=42)
        for train, test in folds.split(texts, labels):
            assert len(test) == 4 and labels[test].sum() == 2
            if grams is None:
                x_train, x_test = indicators[train], indicators[test]
            else:
                vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=grams)
                x_train = vectorizer.fit_transform(texts[train])
                x_test = vectorizer.transform(texts[test])
            model = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42)
            predictions[test] = model.fit(x_train, labels[train]).predict(x_test)
        correct = np.count_nonzero(predictions == labels)
        assert audit[version][f"{analyzer}_cv_accuracy"] == round(correct / 24, 9)
        if grams is None:
            assert correct == (22 if version == "v1" else 12)
        elif version == "v2":
            assert correct <= 14
        split = audit[version]["split_sensitivity"][analyzer]
        values = split["accuracies"]
        assert len(values) == 20
        assert split["minimum"] == min(values) and split["maximum"] == max(values)
        assert split["mean"] == pytest.approx(np.mean(values), abs=1e-9)


def test_v2_proxies_and_exact_probe_noise():
    result = saved("exp3_v2_benchmark")
    cases = v2.load_cases()
    labels = np.array([case["ground_truth_class"] for case in cases])
    truth = labels == structured.TRUE

    def check_rates(row, acceptance):
        for label, key in zip(structured.CLASSES, (
                "random_decoy_fpr", "coherent_misattribution_fpr", "true_mechanism_tpr")):
            assert row[key] == pytest.approx(acceptance[labels == label].mean(), abs=1e-9)
        assert row["accuracy"] == pytest.approx(np.where(truth, acceptance, 1 - acceptance).mean(),
                                                abs=1e-9)

    assert set(result["auditors"]) == set(structured.RULES)
    for name, row in result["auditors"].items():
        check_rates(row, np.array([structured.predict(case)[name] for case in cases]))
    means = np.array([round(sum(case["verbal_rubric_scores"]) / 3, 9) for case in cases])
    assert sorted(means[truth]) == sorted(means[labels == structured.COHERENT])
    assert result["verbal_roc"]["auc_true_vs_coherent"] == .5
    curve = result["verbal_roc"]["curve"]
    assert set(means) <= {row["threshold"] for row in curve}
    for row in curve:
        check_rates(row, means >= row["threshold"])

    budget = result["probe_sensitivity"]["curve"]
    assert {(r["probes_per_case"], r["reliability"]) for r in budget} == {
        (cost, q) for cost in (2, 3, 4) for q in (.5, .75, .9, .95, 1)}
    failures = np.array([[sum(p["falsifies_claim"] for p in case["probes"]
                              if p["in_familiar_envelope"] == familiar)
                          for case in cases] for familiar in (True, False)])
    for row in budget:
        q = row["reliability"]
        familiar, outside = failures
        # Two familiar tests are mandatory. At cost three either outside test is equally likely.
        base = q**(2 - familiar) * (1 - q)**familiar
        extra = {2: 1., 3: ((2 - outside)*q + outside*(1 - q)) / 2,
                 4: q**(2 - outside) * (1 - q)**outside}
        check_rates(row, base * extra[row["probes_per_case"]])
