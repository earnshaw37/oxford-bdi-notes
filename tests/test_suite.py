"""Mechanism checks, reproducibility and portability of the public notebook."""

import getpass
import json
import os
from decimal import Decimal
from pathlib import Path
import re
import socket
import sys
import tarfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import exp1_energy_hierarchy as cell, exp2_geo_confrontation as geo
from src import exp2_niche_nonautonomous as niche, exp3_agentic_rebuttal_audit as audit
from src.common import render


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
    assert len(paths) == 4
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        assert raw == render(json.loads(raw))


def test_public_numbers_and_local_links():
    # Compare decimals including signs and scientific notation. The design
    # strings in the JSON also contain thresholds and model coefficients.
    def decimals(text):
        return {Decimal(n) for n in re.findall(r"[-+]?\d+\.\d+(?:[Ee][-+]?\d+)?",
                                                text.replace("−", "-"))}

    results = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "results").glob("*.json")}
    for doc in [ROOT / "README.md", *(ROOT / "notes").glob("*.md")]:
        raw = doc.read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)]+)\)", raw):
            if not link.startswith("https://"):
                assert (doc.parent / link).exists(), (doc.name, link)
        body = re.sub(r"\[DOI [^\]]+\]|https?://[^)]+|MITNC-1\.0", "", raw)
        experiment = re.match(r"0([123])_", doc.name)
        prefix = "exp" + experiment[1] if experiment else "exp"
        evidence = " ".join(data for name, data in results.items() if name.startswith(prefix))
        assert not decimals(body) - decimals(evidence), doc.name


def test_public_tree_is_portable():
    # Walk the publication tree directly, including new files and this test.
    excluded = {".git", ".agents", ".aws", ".codex", ".venv", "venv", "__pycache__",
                ".pytest_cache", "data_cache"}
    paths = set()
    for where, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in excluded]
        paths.update(Path(where) / f for f in files if not f.endswith((".pyc", ".pyo")))
    assert ROOT / "README.md" in paths
    assert len([p for p in paths if p.parent == ROOT / "notes" and p.suffix == ".md"]) == 4
    assert not any(p.stem.casefold() == "license" for p in paths)
    host = socket.gethostname()
    private = {getpass.getuser(), Path.home().name, host, host.split(".")[0]}
    if os.name == "posix":
        import grp
        import pwd
        private.add(pwd.getpwuid(os.getuid()).pw_name)
        for gid in {os.getgid(), *os.getgroups()}:
            try:
                private.add(grp.getgrgid(gid).gr_name)
            except KeyError:
                pass  # Some environments expose a numeric group without a name.
    names = [re.compile(rf"\b{re.escape(name)}\b") for name in private if name]
    absolute = re.compile(r'(?<![\w.:/])/(?:[\w.-]+)/|(?<!\w)[A-Za-z]:[\\/]|(?<!\w)[~]/')
    for path in paths:
        raw = str(path.relative_to(ROOT)) + "\n" + path.read_text(encoding="utf-8")
        assert str(Path.home()) not in raw and str(ROOT) not in raw
        assert "/" + "home" + "/" not in raw
        local_text = re.sub(r"""https?://[^\s)"']+""", "", raw)
        assert not absolute.search(local_text), path.name
        assert not any(pattern.search(raw) for pattern in names), path.name
