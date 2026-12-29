"""Mechanism checks, reproducibility and portability of the public notebook."""

import getpass
import gzip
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

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import exp1_energy_hierarchy as cell, exp2_geo_confrontation as geo
from src import exp2_niche_nonautonomous as niche, exp3_agentic_rebuttal_audit as audit
from src import exp1_gi_confrontation as gi, exp3_structured_benchmark as structured, run_all
from src.common import render

FIGURES = (
    "fig1_energy_and_gi.png",
    "fig2_niche_and_deconvolution.png",
    "fig3_geo_spatial_stratification.png",
    "fig4_rebuttal_roc_and_audit.png",
)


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
        "exp1_energy_hierarchy", "exp1_gi_confrontation", "exp2_niche_toy",
        "exp2_geo_confrontation", "exp3_agentic_audit", "exp3_structured_benchmark",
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
    note_images = {"01": FIGURES[:1], "02": FIGURES[1:3], "03": FIGURES[3:], "04": ()}
    for doc in [ROOT / "README.md", *(ROOT / "notes").glob("*.md")]:
        raw = doc.read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)]+)\)", raw):
            if not link.startswith("https://"):
                assert (doc.parent / link).exists(), (doc.name, link)
        images = re.findall(r"!\[[^]]*\]\(([^)]+\.png)\)", raw)
        expected = FIGURES if doc.name == "README.md" else note_images[doc.name[:2]]
        assert [(doc.parent / link).resolve() for link in images] == [
            ROOT / "figures" / name for name in expected]
        body = re.sub(r"\[DOI [^\]]+\]|https?://[^)]+|MITNC-1\.0", "", raw)
        experiment = re.match(r"0([123])_", doc.name)
        prefix = "exp" + experiment[1] if experiment else "exp"
        evidence = " ".join(data for name, data in results.items() if name.startswith(prefix))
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
        assert image.info["dpi"] == pytest.approx((200, 200), abs=.01)
        image.verify()
    forbidden = private_names() | {str(Path.home()), str(ROOT), "/" + "home" + "/",
                                   "Software", "CreationTime", "Creation Time"}
    assert not any(item.encode() in raw for item in forbidden)
    assert not re.search(rb"(?:19|20)\d{2}[-/:]\d{2}[-/:]\d{2}|\d{2}:\d{2}:\d{2}", raw)


def test_public_figures_regenerate_from_json_alone(tmp_path):
    # A fresh interpreter can see only the plotting script and six saved inputs here.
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
    assert ROOT / "benchmarks" / "exp3_audit_cases.json" in paths
    assert set((ROOT / "benchmarks").rglob("*.json")) <= paths
    assert {ROOT / "figures" / name for name in FIGURES} <= paths
    assert len([p for p in paths if p.parent == ROOT / "notes" and p.suffix == ".md"]) == 4
    assert not any(p.stem.casefold() == "license" for p in paths)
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


@pytest.mark.parametrize("flag", ["--skip-geo", "--skip-external"])
@pytest.mark.parametrize("skip_figures", [True, False])
def test_cache_free_runner_preserves_both_geo_outputs(tmp_path, monkeypatch, flag, skip_figures):
    from src import make_figures

    outputs = []
    args = ["run_all.py", "--data-dir", str(tmp_path), flag]
    monkeypatch.setattr(sys, "argv", args + (["--skip-figures"] if skip_figures else []))
    monkeypatch.setattr(make_figures, "make_figures", lambda: outputs.append("figures"))
    for module in (cell, niche, audit, structured):
        monkeypatch.setattr(module, "run", lambda: {})
    for module in (gi, geo):
        monkeypatch.setattr(module, "run", lambda *args: pytest.fail("Unexpected GEO call"))
    monkeypatch.setattr(run_all, "save_result", lambda name, data: outputs.append(name))
    run_all.main()
    expected = ["exp1_energy_hierarchy", "exp2_niche_toy", "exp3_agentic_audit",
                "exp3_structured_benchmark"]
    assert outputs == expected + ([] if skip_figures else ["figures"])
